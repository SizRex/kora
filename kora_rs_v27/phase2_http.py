"""Live, loopback-only CLI/HTTP/streaming parity tests for the native Rust server."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import socket
import string
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def tokenizer_check(rust, image, tokenizer):
    # A CPU-only Torch environment can keep the optional HF comparison wheel
    # in the base interpreter. It is never required by the Rust executable.
    try:
        import tokenizers
    except ImportError:
        sys.path.append(str(Path(sys.base_prefix) / "Lib" / "site-packages"))
        import tokenizers
    os.environ["RAYON_NUM_THREADS"] = "2"
    hf = tokenizers.Tokenizer.from_file(str(tokenizer))
    samples = ["", " ", " a    ", "   23.89 ", "It's  a 24 \u00bd\n\n  caf\u00e9?!",
               "C'est l'\u00e2me", "\U0001d49c\u03f0\u01b6\U00010437  \u096b\u09ea -1",
               "\u65e5\u672c\u8a9e T\u00fcrkiye", "\u0303a\u200d\U0001f308\U0001f680?!\n\t", "   'll'S  'RE"]
    chars = string.printable + ("\u00e9\u00df\u00fc\u011f\u042f\u0424\u044e\u0416\u042f\u0419\u0301"
              "\u200d\u00a0\u2019\u1f49\U0001f64c\u00bd\u2175\u00b2\u211d\u0415\U0001d7db"
              "\u0391\u0392\u092e\u0938\u094d\u0924\u0947\U0001f372\U0001f373")
    rng = random.Random(165)
    samples += ["".join(rng.choices(chars, k=rng.randint(1, 270))) for _ in range(500)]
    ref = [x.ids for x in hf.encode_batch(samples, add_special_tokens=False)]
    actual = rust.cli("tokenize", image, "--tokenizer", tokenizer, "--texts", rust.ids("texts", samples))
    check(ref == actual["ids"] and actual["texts"] == samples, "Hugging Face tokenizer mismatch")
    return dict(huggingface=tokenizers.__version__, cases=len(samples), exact_ids=True, exact_utf8=True,
                tokenizer_sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest())


def http_check(rust, image, tokenizer, *, spec=False):
    model_id = "kora-mini" if spec else "kora-v27"
    flags = ["--spec"] if spec else []
    cmd = [rust.binary, "serve", "--model", image, "--tokenizer", tokenizer,
           "--host", "127.0.0.1", "--port", "0", "--model-id", model_id, "--shutdown-stdin",
           "--threads", str(rust.threads), *flags]
    server = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, encoding="utf-8")
    report = dict(cases={}, spec=spec, device="cpu")
    port = None

    def request(method, path, body=None, expected=200):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            raw = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
            client.request(method, path, raw, {"Content-Type": "application/json"})
            response = client.getresponse()
            data = response.read()
            check(response.status == expected, f"{path} returned {response.status}, {data[:200]!r}")
            if expected != 200 or not body or not body.get("stream"):
                check(response.getheader("Content-Type").startswith("application/json"), "Invalid JSON MIME type")
                return json.loads(data)
            check(response.getheader("Content-Type").startswith("text/event-stream"), "Expected SSE")
            records = data.decode("utf-8").split("\n\n")
            check(records[-2:] == ["data: [DONE]", ""], "Missing terminal [DONE]")
            check(all(i.startswith("data: ") for i in records[:-2]), "Malformed SSE event")
            return [json.loads(i[6:]) for i in records[:-2]]
        finally:
            client.close()

    try:
        startup = server.stdout.readline()
        check(bool(startup), "Native server exited before readiness")
        ready = json.loads(startup)
        port = ready["port"]
        check(ready["event"] == "listening" and ready["spec"] == spec, "Bad readiness event")
        check(request("GET", "/health")["device"] == "cpu", "Invalid health response")
        check(request("GET", "/v1/models")["data"][0]["id"] == model_id, "Invalid model list")
        # A header boundary and body may arrive in different TCP packets.
        with socket.create_connection(("127.0.0.1", port), timeout=10) as client:
            body = json.dumps(dict(model=model_id, prompt="hi", max_tokens=2)).encode()
            client.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-")
            time.sleep(.015)
            client.sendall(f"Length: {len(body)}\r\n\r\n".encode()+body[:2])
            time.sleep(.015)
            client.sendall(body[2:])
            response = http.client.HTTPResponse(client)
            response.begin()
            check(response.status == 200 and json.loads(response.read())["usage"]["completion_tokens"] > 0,
                  "Fragmented request failed")
        report.update(health=True, models=True, fragmented_requests=True)
        for chat in (False, True):
            path = "/v1/chat/completions" if chat else "/v1/completions"
            messages = [{"role": "system", "content": "Be brief."},
                        {"role": "user", "content": "Say hello." if spec else "Explain 42 \u03c0 in one line."}]
            text = "red blue red blue" if spec else "An unexpected discovery in 2024 was"
            inputs = dict(messages=messages) if chat else dict(prompt=text)
            cli = ["--messages", rust.ids("chat", messages)] if chat else ["--text", text]
            body = dict(model=model_id, **inputs, temperature=0.73, top_p=0.88, seed=98274,
                        max_tokens=32, return_token_ids=True)
            out = rust.cli("generate", image, "--tokenizer", tokenizer, *cli, *flags, "--tokens", 32,
                           "--temperature", .73, "--top-p", .88, "--seed", 98274)
            tokens = out["tokens"]
            expected = out["text"]
            answer = request("POST", path, {**body, "stream": False})
            choice = answer["choices"][0]
            text_out = choice["message"]["content"] if chat else choice["text"]
            check(text_out == expected and answer["token_ids"] == tokens, "HTTP differs from CLI")
            check(answer["usage"] == dict(prompt_tokens=out["prompt_tokens"], completion_tokens=len(tokens),
                                         total_tokens=out["prompt_tokens"]+len(tokens)), "Usage mismatch")
            stream = request("POST", path, {**body, "stream": True, "stream_options": {"include_usage": True}})
            check(len({i["id"] for i in stream}) == 1, "Stream ID changed")
            check(stream[-1]["choices"] == [] and stream[-1]["usage"] == answer["usage"], "SSE usage mismatch")
            check(stream[-2]["token_ids"] == tokens and
                  stream[-2]["choices"][0]["finish_reason"] == choice["finish_reason"], "SSE token mismatch")
            parts = [i["choices"][0] for i in stream[:-1]]
            if chat:
                check(parts[0]["delta"]["role"] == "assistant", "Missing role")
                streamed = "".join(i["delta"].get("content", "") for i in parts)
            else:
                streamed = "".join(i["text"] for i in parts)
            check(streamed.encode() == expected.encode(), "SSE UTF-8 bytes differ")
            if spec:
                check(answer["kora"]["accepted"] == out["accepted"]
                      and answer["kora"]["proposed"] == out["proposals"], "Speculative accounting mismatch")
            if not chat and len(expected) >= 6 and "\ufffd" not in expected[:6]:
                cut = expected[2:6]
                trimmed = request("POST", path, {**body, "stop": [cut]})
                check(trimmed["choices"][0]["text"] == expected.split(cut)[0]
                      and trimmed["choices"][0]["finish_reason"] == "stop", "Stop string mismatch")
                report["stop_string"] = True
            report["cases"][path] = dict(tokens=len(tokens), events=len(stream), exact_http=True,
                                         exact_sse=True, token_ids=tokens, seed=body["seed"],
                                         text_sha256=hashlib.sha256(expected.encode()).hexdigest())
        request("POST", "/v1/completions", {"model": "bad", "prompt": "ok"}, 404)
        request("POST", "/v1/completions", {"prompt": [123456789]}, 400)
        request("POST", "/v1/chat/completions", {"messages": []}, 400)
        request("GET", "/unknown", expected=404)
        request("POST", "/v1/completions", {"prompt": "text", "max_tokens": 9999999}, 400)
        with ThreadPoolExecutor(max_workers=4) as workers:
            calls = [workers.submit(request, "POST", "/v1/completions",
                                    dict(prompt="Hello", max_tokens=8, seed=91, return_token_ids=True))
                     for _ in range(4)]
            ids = [f.result()["token_ids"] for f in calls]
            check(ids[1:] == ids[:-1], "Concurrent requests leaked state")
        report.update(concurrent_requests=4, error_cases=5)
    finally:
        try:
            out, errors = server.communicate("shutdown\n" if server.poll() is None else None, timeout=12)
        except subprocess.TimeoutExpired:
            server.kill()
            server.communicate()
            raise RuntimeError("Server failed to stop gracefully") from None
        check(server.returncode == 0 and '"stopped"' in out, f"Native server failure: {errors[:250]}")
        if port:
            with socket.socket() as test:
                test.settimeout(.5)
                check(test.connect_ex(("127.0.0.1", port)) != 0, "Server still listening")
        report.update(exit_code=server.returncode, clean_shutdown=True, port_closed=True)
    return report
