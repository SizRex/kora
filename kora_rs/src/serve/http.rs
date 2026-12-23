//! One bounded HTTP/1.1 request per connection. SSE is close-delimited.
use serde_json::{Value, json};
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

const HEAD_LIMIT: usize = 16 * 1024;
const BODY_LIMIT: usize = 1024 * 1024;
const TIMEOUT: Duration = Duration::from_secs(15);
const CORS: &str = "Access-Control-Allow-Origin: *\r\n\
    Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
    Access-Control-Allow-Headers: Content-Type, Authorization, Accept, *\r\n\
    Connection: close\r\n";

pub(super) enum Incoming {
    Health,
    Models,
    Preflight,
    Completion { chat: bool, body: Vec<u8> },
}

pub(super) struct Error(pub u16, pub &'static str);

impl Error {
    pub fn json(&self) -> Value {
        let kind = if self.0 >= 500 {
            "server_error"
        } else {
            "invalid_request_error"
        };
        json!({"error":{"message":self.1, "type":kind, "param":null, "code":self.0}})
    }
    pub fn send(&self, stream: &mut TcpStream) -> io::Result<()> {
        respond(stream, self.0, &self.json())?;
        // Closing with unread bytes can reset the socket and discard a 413.
        // Send FIN first, then drain a bounded amount of the in-flight body.
        stream.shutdown(std::net::Shutdown::Write)?;
        let deadline = Instant::now() + Duration::from_millis(100);
        let mut buffer = [0; 8192];
        for _ in 0..=(BODY_LIMIT / buffer.len()) {
            if read_some(stream, &mut buffer, deadline).is_err() {
                break;
            }
        }
        Ok(())
    }
}

fn read_some(stream: &mut TcpStream, dst: &mut [u8], deadline: Instant) -> Result<usize, Error> {
    let remaining = deadline
        .checked_duration_since(Instant::now())
        .ok_or(Error(400, "Request timed out"))?;
    let n = stream
        .set_read_timeout(Some(remaining))
        .and_then(|_| stream.read(dst))
        .map_err(|_| Error(400, "Could not read request"))?;
    if n == 0 {
        return Err(Error(400, "Incomplete request"));
    }
    Ok(n)
}

pub(super) fn read(stream: &mut TcpStream) -> Result<Incoming, Error> {
    let _ = stream.set_write_timeout(Some(TIMEOUT));
    let _ = stream.set_nodelay(true);
    let deadline = Instant::now() + TIMEOUT;
    let mut buffer = [0; HEAD_LIMIT];
    let mut used = 0usize;
    let end = loop {
        if used == HEAD_LIMIT {
            return Err(Error(413, "Request headers too large"));
        }
        let start = used.saturating_sub(3);
        used += read_some(stream, &mut buffer[used..], deadline)?;
        if let Some(pos) = buffer[start..used]
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
        {
            break start + pos + 4;
        }
    };
    let malformed = || Error(400, "Malformed HTTP request");
    let headers = std::str::from_utf8(&buffer[..end - 4]).map_err(|_| malformed())?;
    if headers
        .bytes()
        .any(|b| b.is_ascii_control() && !matches!(b, b'\r' | b'\n' | b'\t'))
    {
        return Err(malformed());
    }
    let mut lines = headers.split("\r\n");
    let mut request = lines.next().ok_or_else(malformed)?.split(' ');
    let (Some(method), Some(target), Some("HTTP/1.1" | "HTTP/1.0"), None) = (
        request.next(),
        request.next(),
        request.next(),
        request.next(),
    ) else {
        return Err(malformed());
    };
    if !target.starts_with('/') || target.contains(char::is_whitespace) || method.is_empty() {
        return Err(malformed());
    }
    let mut length = None;
    let mut expect = false;
    for line in lines {
        let (key, value) = line.split_once(':').ok_or_else(malformed)?;
        if key.is_empty()
            || !key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_|~\x60".contains(&b))
            || value.contains(['\r', '\n'])
        {
            return Err(malformed());
        }
        let value = value.trim_matches([' ', '\t']);
        if key.eq_ignore_ascii_case("Content-Length") {
            if length.is_some() || value.is_empty() || !value.bytes().all(|c| c.is_ascii_digit()) {
                return Err(Error(400, "Invalid or duplicate Content-Length"));
            }
            let len = value.parse::<usize>().unwrap_or(usize::MAX);
            if len > BODY_LIMIT {
                return Err(Error(413, "Request body exceeds 1 MiB"));
            }
            length = Some(len);
        } else if key.eq_ignore_ascii_case("Transfer-Encoding") {
            return Err(Error(
                400,
                "Transfer-Encoding is unsupported. Send a Content-Length",
            ));
        } else if key.eq_ignore_ascii_case("Expect") {
            if !value.eq_ignore_ascii_case("100-continue") {
                return Err(malformed());
            }
            expect = true;
        }
    }
    let path = target.split('?').next().unwrap();
    let chat = match (method, path) {
        ("OPTIONS", _) => return Ok(Incoming::Preflight),
        ("GET", "/health") => return Ok(Incoming::Health),
        ("GET", "/v1/models") => return Ok(Incoming::Models),
        ("POST", "/v1/chat/completions") => true,
        ("POST", "/v1/completions") => false,
        _ => return Err(Error(404, "Unknown endpoint")),
    };
    let len = length.ok_or(Error(400, "Content-Length is required"))?;
    if expect && used == end {
        stream
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .map_err(|_| malformed())?;
    }
    let mut body = vec![0; len];
    let mut have = len.min(used - end);
    body[..have].copy_from_slice(&buffer[end..end + have]);
    while have < len {
        have += read_some(stream, &mut body[have..], deadline)?;
    }
    Ok(Incoming::Completion { chat, body })
}

pub(super) fn respond(stream: &mut TcpStream, status: u16, value: &Value) -> io::Result<()> {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let body = if status == 204 {
        Vec::new()
    } else {
        serde_json::to_vec(value)?
    };
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\n{CORS}Content-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )?;
    stream.write_all(&body)
}

pub(super) fn begin_stream(stream: &mut TcpStream) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\n{CORS}Content-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n\r\n"
    )
}

pub(super) fn event(stream: &mut TcpStream, value: &Value) -> io::Result<()> {
    stream.write_all(format!("data: {value}\n\n").as_bytes())?;
    stream.flush()
}

pub(super) fn done(stream: &mut TcpStream) -> io::Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}
