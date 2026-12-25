"""Offline CPU audit with synthetic weights and a short-lived loopback HTTP server."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import string
import subprocess
import sys
import tempfile
import time
import unicodedata

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                  TOKENIZERS_PARALLELISM="false", PYTHONUTF8="1")
ROOT = Path(__file__).resolve().parent
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve()
BIN = TARGET / "release" / ("kora-rs.exe" if os.name == "nt" else "kora-rs")
import torch  # noqa: E402 -- establish CPU-only environment before torch
from export_kora_bin import PREFIX, align, encoded, export, sha, storage_size  # noqa: E402
import check_cuda_cpu as cuda_check  # noqa: E402


def run(cmd, *, error=None, env=None, stdin=None):
    p = subprocess.run(
        list(map(str, cmd)),
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, **(env or {})},
        input=stdin,
        timeout=900,
        errors="replace",
        check=False,
    )
    if error is not None:
        if p.returncode == 0 or error.lower() not in p.stderr.lower():
            raise AssertionError(
                f"Expected {error!r}, got {p.returncode} {p.stdout[:600]} {p.stderr[:1200]}"
            )
    elif p.returncode:
        raise RuntimeError(f"{cmd}\n{p.stdout[-3200:]}\n{p.stderr[-3200:]}")
    return p


def check(ok, msg):
    if not ok:
        raise AssertionError(msg)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")


def progress(text):
    print(text, flush=True)


def import_references(kora_dir, bayes_dir):
    global km, data, chat, train, bg
    sys.path[:0] = [str(kora_dir.resolve()), str(bayes_dir.resolve())]
    import kora_model as km
    import kora_data as data
    import kora_chat as chat
    import kora_train as train
    import v6_bayes_guard as bg


def texts(seed=911):
    rng = random.Random(seed)
    yield "def merge(a, b):\n    return a + b\n  Bonjour, monde! It's Kora 2026.\n"
    yield "python code abc def T4 repeated string\n" * 8
    for _ in range(16000):
        yield "".join(rng.choices(string.ascii_letters, k=rng.randint(9, 18)))


def tokenizer(home, n):
    t = data.fit(texts() if n > 1024 else list(sample_texts()) + list(small_corpus()), n)
    path = home / "tokenizer.json"
    path.write_text(t.to_str(), encoding="utf8")
    return t, path


def small_corpus():
    import itertools

    yield from itertools.islice(texts(), 70)


def sample_texts():
    yield ""
    yield " \t  \n"
    yield "Things aren't as they'd've seemed. It's 2026."
    yield "Bonjour, Tokyo! 数字１２３ ⅩⅢ e\u0301 é 🚀"
    yield "x = 42\n\n\tprint(x // 2)\r\n    # hello"
    yield "\x60\x60\x60python\nprint('ok')\n\x60\x60\x60"
    yield "~~~\nline\n~~~"
    yield "    000  22 ٣ غ ℝ  ''s +## 1𐅊"
    yield "abc abcabc abcd !?!\n\n  x \t\n\t y"
    yield "def hello(name: str):\n    return 'Hello ' + name\n"
    yield "a" * 128
    yield "ßŚक्\u200dषৎ你好🙂 🧑🏽\u200d💻\0tail"
    rng = random.Random(101)
    for _ in range(60):
        yield "".join(rng.choices("t'aH xyzαΩ!?/:[](){}@1234Ⅷ  ½\u00a0\n\t🙂\u0301", k=rng.randint(1, 120)))


def make_model(cfg, seed):
    torch.manual_seed(seed)
    m = km.Model(cfg).eval()
    with torch.no_grad():
        for reader in m.semantic.values():
            # Exercise selection bias independently of the unmodified read probabilities.
            for k in ("b1", "b2", "ema1", "ema2"):
                getattr(reader, k).uniform_(-0.28, 0.28)
    return m


def save_source(home, model, tok_path, mode):
    path = home / ("model_fp32.pt" if mode == "fp32" else "model_bf16.pt")
    meta = {"tokenizer_sha256": sha(tok_path.read_bytes()), "stage": "synthetic", "step": 0}
    freq = torch.arange(model.c.vocab, dtype=torch.int64)
    obj = train.export_object(model, meta, freq)
    if mode == "fp32":
        obj["model"] = model.state_dict()
    torch.save(obj, path)
    del obj
    return path


def inspect_q4(mm, off, desc, src, dest):
    """Independently unpack both planes, including row tails, into the PyTorch oracle."""
    rows, cols = src.shape
    groups = (cols + 31) // 32
    count = rows * groups
    scales_at = off + align(count * 16)
    check(desc["size"] == scales_at - off + 2 * count and scales_at % 64 == 0, "Q4_0 layout")
    packed = torch.frombuffer(mm, dtype=torch.uint8, count=count * 16, offset=off)
    packed = packed.view(rows, groups, 16)
    scales = torch.frombuffer(mm, dtype=torch.float16, count=count, offset=scales_at).view(rows, groups)
    chunk = max(1, (1 << 20) // (groups * 32))
    for j in range(0, rows, chunk):
        span = slice(j, j + chunk)
        x = src[span].float()
        padded = torch.zeros((len(x), groups * 32))
        padded[:, :cols] = x
        padded = padded.view(-1, groups, 32)
        # Compare with the source, not a second invocation of the exporter.
        neg, pos = -padded.amin(-1), padded.amax(-1)
        expected = torch.where(neg >= pos, neg / 8, -pos / 8).half()
        check(torch.equal(scales[span], expected), "Q4_0 scale")
        s = scales[span].float().unsqueeze(-1)
        p = packed[span]
        q = torch.cat((p % 16, p // 16), dim=-1).float() - 8
        want = torch.round(padded / torch.where(s == 0, 1, s)).clamp(-8, 7)
        check(torch.equal(q, want), "Q4_0 nibble order, rounding or padding")
        if dest is not None:
            dest[span].copy_((q * s).flatten(1)[:, :cols])
    return count


def check_q4_edges():
    x = torch.zeros(5, 33)
    x[0, :32] = torch.arange(-8, 8).repeat(2)
    x[1, 0], x[1, 16], x[1, 32] = 8, -8, 1
    x[2, 0], x[2, 1] = 8 * 2.0**-24, 2.0**-24
    x[3, 0] = 65504 * 8
    raw = bytearray(b"".join(encoded(x, "q4_0")))
    check(len(raw) == storage_size(x, "q4_0"), "Q4_0 odd-width size")
    check(raw[:16] == bytes(i * 17 for i in range(16)), "Q4_0 signed range")
    restored = torch.empty_like(x)
    inspect_q4(raw, 0, {"size": len(raw)}, x, restored)
    check(torch.equal(restored[0], x[0]) and torch.equal(restored[2:], x[2:]), "Q4_0 extrema")
    check(restored[1].tolist()[::16] == [7, -8, 1], "Q4_0 signed tie or partial group")
    for value in (float("nan"), float("inf"), 65536 * 8):
        try:
            list(encoded(torch.full((1, 32), float(value)), "q4_0"))
        except ValueError:
            continue
        raise AssertionError("invalid Q4_0 source accepted")
    return dict(zero=True, odd_width=True, extrema=True, subnormal=True, overflow_rejected=True)


def inspect_bin(path, obj, reload_to=None):
    # Independent layout + quantization check against the actual source state_dict.
    import mmap

    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mm:
        magic, version, js, size, nt, checksum = PREFIX.unpack_from(mm)
        check(magic == b"KORA1\0\0\0" and version == 1 and size == len(mm), "header")
        check(hashlib.sha256(memoryview(mm)[64:]).digest() == checksum, "payload hash")
        head = json.loads(mm[64 : 64 + js])
        off = align(64 + js)
        check(
            sha(mm[off : off + nt]) == head["tokenizer_sha256"] == obj["meta"]["tokenizer_sha256"],
            "tokenizer hash",
        )
        base = align(off + nt)
        expected = {**obj["model"], "frequency": obj["frequency"]}
        check(set(head["tensors"]) == set(expected), "all tensor names")
        checked, qrows, fp32_buffers, q4_groups = 0, 0, 0, 0
        for name, desc in head["tensors"].items():
            src = expected[name]
            off = base + desc["offset"]
            check(off % 64 == 0 and list(src.shape) == desc["shape"], name)
            dtype = desc["dtype"]
            routing = name.startswith("semantic.") and name.split(".")[-1] in ("b1", "b2", "ema1", "ema2")
            if routing:
                check(dtype == "f32", "routing buffer cast")
                fp32_buffers += 1
            if head["mode"] == "q4_0" and src.ndim == 2 and not routing:
                check(dtype == "q4_0", f"unquantized matrix {name}")
            if dtype == "q4_0":
                dest = None if reload_to is None else reload_to[name]
                q4_groups += inspect_q4(mm, off, desc, src, dest)
            elif dtype == "q8":
                qrows += src.shape[0]
                q = torch.frombuffer(mm, dtype=torch.int8, count=src.numel(), offset=off).reshape(src.shape)
                scales = torch.frombuffer(
                    mm, dtype=torch.float32, count=src.shape[0], offset=off + align(src.numel())
                )
                for j in range(0, src.shape[0], 1024):
                    ss = slice(j, j + 1024)
                    x = src[ss].float()
                    s = x.abs().amax(dim=1) / 127
                    s[s == 0] = 1.0
                    check(torch.equal(s, scales[ss]), f"Q8 scale {name}")
                    check(
                        torch.equal(q[ss], (x / s[:, None]).round().clamp(-127, 127).to(torch.int8)),
                        f"Q8 row {name}",
                    )
                    if reload_to is not None:
                        reload_to[name][ss].copy_(q[ss].float() * s[:, None])
                del q, scales
            else:
                dt = {"f32": torch.float32, "bf16": torch.bfloat16, "i64": torch.int64}[dtype]
                t = torch.frombuffer(mm, dtype=dt, count=src.numel(), offset=off).reshape(src.shape)
                check(torch.equal(t, src.to(dt)), f"lossless storage {name}")
                if reload_to is not None and name != "frequency":
                    reload_to[name].copy_(t)
                del t
            checked += 1
    return dict(
        bytes=size,
        payload_sha256=checksum.hex(),
        checked_tensors=checked,
        q8_rows=qrows,
        q4_groups=q4_groups,
        fp32_routing_buffers=fp32_buffers,
    )


def bayes_reference():
    rows = []
    rng = random.Random(817)
    for i in range(96):
        g = [0.0, 0.049, 0.05, 0.149, 0.15, 0.349, 0.35, 0.9, rng.random()][i % 9]
        base = -rng.uniform(0.5, 10.0)
        mass = -rng.uniform(0.05, 15.0)
        kora = math.log((1 - g) * math.exp(base) + g * math.exp(mass))
        rows.append([g, base, kora, float(i in (0, 21, 64))])
    g, base, kora, bos = torch.tensor(rows, dtype=torch.float64).T
    trace = bg.trace(base, kora, g, bos=bos.bool())
    state = bg.BayesianCopyGuard()
    online32, scores16 = [], []
    for i, (gate, b, k, is_bos) in enumerate(zip(g, base, kora, bos)):
        if is_bos:
            state.reset()
        online32.append(state.predict(gate.float()).item())
        # Keep the original four FP32 evidence values. Score them in FP64 so
        # storage precision is not conflated with error in the probability formula.
        w = bg.factor(state.d.double(), bg.classes(gate))
        scores16.append(bg.interpolate(b, k, w))
        state.observe(gate.float(), b.float(), k.float())
    return dict(
        rows=rows,
        adjusted64=trace["adjusted"].tolist(),
        online32=online32,
        bits64=float(-trace["B3"].sum() / math.log(2.0)),
        bits16=float(-torch.stack(scores16).sum() / math.log(2.0)),
    )


def echo_reference(tok):
    ids = data.plain(tok, "abcdefghijabcdefghijabcd A B 987654")
    limit = min(24, len(ids))
    prefix = [0, 2, 55, 5, 3] + ids + [5, 4]
    guard = chat.EchoGuard(tok, prefix, limit)
    cases = []
    for text, trail in [
        ("", ids[: limit - 1]),
        ("", ids[:limit]),
        ("", ids),
        ("\x60\x60\x60python\n", ids),
        ("~~~\n", ids),
        ("~~~\nx\n~~~\n", ids),
        ("\x60\x60\x60\n~~~\n", ids),
        ("", ids + [34]),
    ]:
        output = data.plain(tok, text) + trail
        cases.append(dict(prompt=prefix, output=output, limit=limit, expected=guard.scale(output)))
    check({c["expected"] for c in cases} == {0.15, 1.0}, "missing EchoGuard branch")
    return cases


def bayes_generate(model, prefix, n):
    state = bg.BayesianCopyGuard()
    cache = model.make_cache()
    result = []
    prev = None
    for i in range(len(prefix) + n - 1):
        token = prefix[i] if i < len(prefix) else result[-1]
        if token == 0:
            state.reset()
        elif prev is not None:
            g, lm, mixed = prev
            state.observe(g, lm[token].log(), mixed[token].log())
        h, info = model.features(torch.tensor([[token]]), cache=cache)
        logits = model.head(h)
        p = info["pointer"]
        lm = logits.softmax(-1)[0, 0]
        mixed = km.full_probs(logits, p)[0, 0]
        g = p["lam"].reshape(())
        adaptive = state.predict(g)
        prob = (lm * (1.0 - adaptive)).scatter_add(0, p["src"].flatten(), adaptive * p["alpha"].flatten())
        prev = (g, lm, mixed)
        if i >= len(prefix) - 1:
            result.append(int(prob.argmax()))
    return result


NATURAL = [0, 274, 334, 111, 284, 86]  # fixed seed 2251, first draft matches without override
PROMPT = [0, 37, 84, 37, 84, 37, 86, 0, 3, 109, 110, 111, 109, 110, 111, 109, 110, 111, 5, 4]


@torch.inference_mode()
def transaction_snapshots(model, x, ids):
    trial = km.GreedyState(model, x, draft=True)
    snapshots, turn, pos = [], 0, 0
    while pos < len(ids):
        if len(ids) - pos == 1:
            committed = trial.single(canonical=True)
        else:
            target = ids[pos + 1]
            proposal = target if turn % 2 == 0 else int(target == 0)
            committed = trial.speculate(torch.tensor([[proposal]]))
        check(committed[0].tolist() == ids[pos : pos + committed.shape[1]], "PyTorch verifier")
        pos += committed.shape[1]
        if turn in (0, 1) or pos == len(ids):
            cache = trial.cache
            k = cache.pos
            # PyTorch stores the preceding key at a source position. The
            # Rust cache stores K at its own position, then shifts on read.
            key = torch.cat([cache.copy_kv[0, 0, 1:k], cache.last_key[0]], dim=0)
            value = cache.copy_kv[1, 0, :k]
            check(
                not cache.kv[..., k:, :].count_nonzero() and not cache.copy_kv[:, :, k:].count_nonzero(),
                "PyTorch left uncommitted suffix data",
            )
            snapshots.append(
                dict(
                    turn=turn,
                    ids=cache.ids[0, 2 : 2 + k].tolist(),
                    start=int(cache.start.item()),
                    next=int(trial.next.item()),
                    hidden=trial.last.flatten().tolist(),
                    kv=cache.kv[:, :, 0, :, :k].permute(0, 3, 1, 2, 4).flatten(1).tolist(),
                    draft=trial.draft.kv[:, 0, :, :k].permute(2, 0, 1, 3).flatten().tolist(),
                    copy=torch.cat([key, value], dim=1).flatten().tolist(),
                    alignment=cache.last_alignment.flatten().tolist(),
                )
            )
        turn += 1
    return snapshots


@torch.inference_mode()
def make_reference(model, tok, prefix, n=32, guards=False, rollback=False):
    x = torch.tensor([prefix], dtype=torch.long)
    h, info = model.features(x, cache=model.make_cache())
    lm = model.head(h)
    p = info["pointer"]
    logits = km.full_probs(lm, p).clamp_min(torch.finfo(torch.float32).tiny).log() if p else lm
    draft = model.head(model.mtp(h, x, model)) if model.mtp else None
    slots = [j for reader in info["semantic"].values() for j in reader["slots"].flatten().tolist()]
    ids, _ = km.generate(model, prefix, n, spec=False)
    ref = dict(
        prompt=prefix,
        lm_logits=lm[0].tolist(),
        logits=logits[0].tolist(),
        argmax=logits[0].argmax(-1).tolist(),
        ids=ids,
        slots=slots,
        rollback=rollback,
        guarded=guards,
    )
    if draft is not None:
        ref["mtp_logits"] = draft[0].tolist()
    if p is not None:
        ref["lambda"] = p["lam"].flatten().tolist()
        if "lift" in p:
            ref["lift"] = p["lift"].flatten().tolist()
    if rollback:
        ref["snapshots"] = transaction_snapshots(model, x, ids)
    if guards:
        ref.update(
            tokenization=[(s, data.plain(tok, s)) for s in sample_texts()],
            echo=echo_reference(tok),
            bayes=bayes_reference(),
            bayes_ids=bayes_generate(model, prefix, n),
        )
    return ref


def invoke(path, command, *args, **kw):
    return run([BIN, command, "--model", path, *args], **kw)


def verify(path, home, ref, scalar=False, no_wide=False):
    dump(home / "ref.json", ref)
    env = {"KORA_SCALAR": "1"} if scalar else {}
    if no_wide:
        env["KORA_DISABLE_AVX512"] = "1"
    p = invoke(path, "verify", "--ref", home / "ref.json", env=env)
    result = json.loads(p.stdout)
    check(result["pass"] and result["decode_ids"] == ref["ids"], "verification")
    return result


def batch_checks(path, home, tok, model):
    inp = home / "prompts.jsonl"
    short = [0, 9, 13, 9, 13, 9, 13, 11]
    rows = [
        {"task_id": "HumanEval/0", "prompt": "def f(x):\n    ", "stops": []},
        {"id": 2, "ids": PROMPT, "max_tokens": 23, "stops": []},
        {"id": 3, "ids": short, "stops": []},
        {"id": "test", "prompt": "Hello!", "chat": True, "stops": []},
        {"id": 5, "ids": [0, 99, 99, 99], "max_tokens": 1, "stops": []},
        {"id": 6, "ids": [0, 23, 24, 23, 24, 0, 123, 123, 123], "max_tokens": 11, "stops": []},
        {"id": 7, "ids": [0, 20, 10, 12, 0, 13, 19, 20, 21, 22], "max_tokens": 17, "stops": []},
        {"id": 8, "ids": [0, 3, 80, 80, 80, 80, 5, 4], "max_tokens": 12, "stops": []},
    ]
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")

    def gen(batch, spec, bayes=False):
        out = home / f"result-{batch}.jsonl"
        opt = (["--spec"] if spec else []) + (["--bayes-guard"] if bayes else [])
        invoke(
            path,
            "batch-gen",
            "--prompts" if spec else "--in",
            inp,
            "--out",
            out,
            "--batch",
            batch,
            "--max-tokens",
            32,
            "--max-user-copy-run",
            3,
            *opt,
        )
        data = [json.loads(s) for s in out.read_text(encoding="utf8").splitlines()]
        check(
            len(data) == len(rows)
            and [r["id"] for r in data] == [r.get("id", r.get("task_id")) for r in rows],
            "batch order",
        )
        for r in data:
            check(r["text"] == tok.decode(r["ids"], skip_special_tokens=False), "batch decode")
        return [r["ids"] for r in data]

    baseline = gen(1, False)
    check(baseline == gen(4, False) == gen(1, True) == gen(4, True), "batch/spec ID mismatch")
    check(gen(1, False, True) == gen(4, True, True), "batch Bayes ID mismatch")
    with torch.inference_mode():
        for row, got in zip(rows, baseline):
            prefix = row.get("ids")
            if prefix is None:
                prefix = (
                    data.chat_record(
                        tok, [{"role": "user", "content": row["prompt"]}], model.c.context, True
                    )
                    if row.get("chat")
                    else [0] + data.plain(tok, row["prompt"])
                )
            expected, _ = km.generate(model, prefix, len(got), echo=chat.EchoGuard(tok, prefix, 3))
            check(expected == got, f"batch PyTorch mismatch {got} vs {expected}")
    rows[0]["stops"] = [baseline[0][0]]
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    out = home / "stop.jsonl"
    invoke(
        path,
        "batch-gen",
        "--in",
        inp,
        "--out",
        out,
        "--batch",
        4,
        "--max-tokens",
        32,
        "--spec",
        "--max-user-copy-run",
        3,
    )
    stopped = [json.loads(x) for x in out.read_text(encoding="utf8").splitlines()]
    check(stopped[0]["ids"] == [baseline[0][0]] and stopped[0]["text"] == "", "stop handling")
    check([x["ids"] for x in stopped[1:]] == baseline[1:], "stop leaked between lanes")
    return dict(
        requests=len(rows),
        tokens=sum(map(len, baseline)),
        batch_1_vs_4=True,
        spec_vs_greedy=True,
        pytorch_ids=True,
        mixed_lengths=True,
        stop_isolation=True,
        bayes_echo=True,
    )


def small_config():
    return km.Config(
        vocab=384,
        d=96,
        layers=6,
        heads=6,
        kv=2,
        ff=224,
        context=96,
        bi=257,
        tri=193,
        mem=16,
        static_layers=(1, 4),
        shared_layers=(1, 3, 5),
        independent_layers=(1, 4),
        sem_heads=3,
        sem_side=12,
        sem_key=8,
        sem_value=12,
        depth_stride=2,
    )


def negative_tests(home, path, source, tok_path):
    wrong = home / "wrong.json"
    wrong.write_bytes(tok_path.read_bytes() + b"\n")
    try:
        export(source, wrong, home / "bad.bin")
    except ValueError as e:
        check("SHA-256" in str(e), "tokenizer checksum message")
    else:
        raise AssertionError("incorrect tokenizer accepted")
    modified = json.loads((home / "ref.json").read_text(encoding="utf8"))
    modified["argmax"][0] = (modified["argmax"][0] + 1) % 384
    dump(home / "wrong-ref.json", modified)
    invoke(path, "verify", "--ref", home / "wrong-ref.json", error="argmax mismatch")
    corrupt = home / "corrupt.bin"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    corrupt.write_bytes(raw)
    invoke(corrupt, "bench", error="SHA-256")
    corrupt.write_bytes(raw[:-10])
    invoke(corrupt, "bench", error="truncated")
    # Ensure layout checks still fail after a fresh checksum.
    raw[-1] ^= 1
    magic, version, js, length, nt, _ = PREFIX.unpack_from(raw)
    old = bytes(raw[64 : 64 + js])
    new = old.replace(b'"offset":0,', b'"offset":1,', 1)
    check(old != new, "corruption fixture")
    raw[64 : 64 + js] = new
    raw[:64] = PREFIX.pack(magic, version, js, length, nt, hashlib.sha256(raw[64:]).digest())
    corrupt.write_bytes(raw)
    invoke(corrupt, "bench", error="invalid aligned layout")
    invoke(path, "bench", "--batch", 65, error="1..64")
    invoke(path, "bench", "--device", "cpu", "--cuda-graph", error="requires")
    invoke(path, "bench", "--max-tokens", 1000, error="context")
    invoke(path, "chat", "--prompt", "<|user|>", "--max-tokens", 2, error="reserved")
    invalid = home / "invalid.jsonl"
    invalid.write_text('{"ids":[0,999999]}\n', encoding="utf8")
    keep = home / "keep.jsonl"
    keep.write_text("original", encoding="utf8")
    invoke(path, "batch-gen", "--in", invalid, "--out", keep, error="out-of-range")
    check(keep.read_text(encoding="utf8") == "original", "atomic output failure")
    return dict(
        tokenizer_sha=True,
        payload_sha=True,
        truncation=True,
        layout=True,
        invalid_token=True,
        bad_context=True,
        bad_batch=True,
        invalid_device_option=True,
        reserved_tokens=True,
        atomic_output=True,
        bad_reference_rejected=True,
    )


def make_image(home, source, tok_path, mode, model):
    path = home / f"{mode}.bin"
    out = export(source, tok_path, path, mode)
    obj = torch.load(source, mmap=True, weights_only=True, map_location="cpu")
    with torch.no_grad():
        layout = inspect_bin(path, obj, model.state_dict())
    check(out["payload_sha256"] == layout["payload_sha256"], "export checksum")
    return path, layout


def future_script_checks(path, home):
    import run_kora_rs_colab as future
    import kora_eval

    cfg, tok, _ = future.load_image(path)
    argv = [
        "--keep-forever",
        "--model",
        str(path),
        "--out",
        str(home),
        "--max-tokens",
        "16",
        "--human",
        "fake-h.jsonl",
        "--mbpp",
        "fake-m.jsonl",
        "--limit",
        "1",
        "--generation-only",
    ]
    dry = json.loads(run([sys.executable, "-B", ROOT / "run_kora_rs_colab.py", *argv, "--dry-run"]).stdout)
    check(not dry["launched"] and dry["keep_forever"], "no-launch contract")
    parsed = future.args_for(argv)
    samples = dict(
        human=dict(
            task_id="HumanEval/synthetic",
            prompt="def inc(x):\n",
            test="def check(f): assert f(1) == 2",
            entry_point="inc",
        ),
        mbpp=dict(task_id=10001, text="Double x.", test_list=["assert f(2)==4"], test_setup_code=""),
    )
    for name, row in samples.items():
        local = home / (name + "-local.jsonl")
        local.write_text(json.dumps(row) + "\n", encoding="utf8")
        rows = future.read_rows(local, name, 1)
        for chat_mode in [False, True]:
            parsed.chat = chat_mode
            request, prompt, _ = future.task(name, row, tok, cfg["context"], 16, chat_mode)
            if name == "human":
                task = "Complete this Python function. Return Python only.\n" + row["prompt"]
                raw = row["prompt"]
            else:
                task = row["text"] + "\n" + "\n".join(row["test_list"])
                raw = "# " + task.replace("\n", "\n# ") + "\n"
            prefix = (
                data.chat_record(tok, [dict(role="user", content=task)], cfg["context"], True)
                if chat_mode
                else [0] + data.plain(tok, raw)
            )
            check(prefix[-(cfg["context"] - 16) :] == request["ids"], "benchmark prompt mismatch")
            for answer in [
                "    return x+1\n\nassert False",
                "<think>test</think>\ndef f(x): return x*2",
                "\x60\x60\x60python\n    return x+1\n\x60\x60\x60",
                "<think>missing",
            ]:
                check(
                    future.extract(answer, prompt, name) == kora_eval.extract_answer(answer, prompt, name),
                    "answer extraction",
                )
            score = future.evaluate(
                name, rows, parsed, BIN, ["--model", path, "--device", "cpu", "--spec"], tok, cfg, None
            )
            check(
                score["n"] == 1 and score["pass1"] is None and score["generation"]["tokens"] > 0,
                "synthetic generation-only fixture",
            )
    return dict(
        local_synthetic_inputs=2,
        formats_per_task=2,
        extraction_matches_reference=True,
        dry_run_no_launch=True,
        generated_code_executed=False,
    )


def context_boundary(home):
    cfg = dataclasses.replace(small_config(), context=2048)
    _, token_path = tokenizer(home, cfg.vocab)
    m = make_model(cfg, 642)
    source = save_source(home, m, token_path, "bf16")
    path, _ = make_image(home, source, token_path, "bf16", m)
    rng = random.Random(111)
    seq = [0] + [rng.randint(8, cfg.vocab - 1) for _ in range(2031)]
    seq[127] = seq[128] = seq[859] = 0
    seq[-12:] = [88, 98, 91] * 4
    with torch.inference_mode():
        expected, _ = km.generate(m, seq, 16)
    inp = home / "limit.jsonl"
    inp.write_text(json.dumps(dict(ids=seq, stops=[])) + "\n", encoding="utf8")
    outputs = []
    for spec in (False, True):
        out = home / "limit-out.jsonl"
        invoke(
            path, "batch-gen", "--in", inp, "--out", out, "--max-tokens", 16, *(["--spec"] if spec else [])
        )
        outputs.append(json.loads(out.read_text(encoding="utf8"))["ids"])
    check(expected == outputs[0] == outputs[1], "end of context, tile split or packed BOS mismatch")
    invoke(path, "batch-gen", "--in", inp, "--out", out, "--max-tokens", 17, error="context")
    return dict(
        prompt=len(seq),
        generated=16,
        context=cfg.context,
        packed_bos=[0, 127, 128, 859],
        bit_exact=True,
        pytorch_exact=True,
        overflow_rejected=True,
    )


def variant_suite(home):
    reports = {}
    cfg = small_config()
    tok, tp = tokenizer(home, cfg.vocab)
    for name, changes in [
        ("dense", dict(semantic="none", copydoc="none", static_engram=False, depth_route=False, mtp=False)),
        ("independent_dual", dict(semantic="independent", copydoc="dual")),
        ("single_no_witness", dict(witness=False, confidence_guard=False, depth_route=False)),
        ("generated_bos", {}),
        ("near_tie", {}),
    ]:
        m = make_model(dataclasses.replace(cfg, **changes), 234)
        prefix = PROMPT
        with torch.no_grad():
            if name == "generated_bos":
                m.emb.weight[0].mul_(40.0)
                prefix = [0]
            if name == "near_tie":
                for bank in [m.bank.k1, m.bank.k2]:
                    bank[0].copy_(bank[0, :1].clone().expand_as(bank[0]))
                for reader in m.semantic.values():
                    reader.b1[0].fill_(-1.0)
                    reader.b1[0, :5] = torch.tensor([0.9, 0.7, 0.5, 0.3, 0.29999])
                    reader.b2[0].fill_(-2.0)
                    reader.b2[0, 0] = 1.0
        src = save_source(home, m, tp, "bf16")
        path, _ = make_image(home, src, tp, "bf16", m)
        ref = make_reference(m, tok, prefix, n=12, rollback=name == "generated_bos")
        if name == "generated_bos":
            check(ref["ids"] == [0] * 12, "BOS fixture did not reset")
        result = verify(path, home, ref)
        if name == "near_tie":
            check(result["near_tie_count"] > 0, "canonical semantic address path untested")
        report = dict(verify=result)
        if name != "independent_dual":
            report["cuda_sim"] = cuda_check.verify_sim(run, path, home)
        reports[name] = report
    reports["context_boundary"] = context_boundary(home)
    return reports


def quantization_error(bf16, quantized):
    def max_abs(field):
        return float((torch.tensor(bf16[field]) - torch.tensor(quantized[field])).abs().max())

    check(len(bf16["ids"]) == len(quantized["ids"]), "different decode lengths")
    return dict(
        reference="PyTorch FP32 compute on BF16 weights and independently dequantized weights",
        lm_max_abs_diff_vs_bf16=max_abs("lm_logits"),
        max_abs_diff_vs_bf16=max_abs("logits"),
        equal_ids_vs_bf16=sum(x == y for x, y in zip(bf16["ids"], quantized["ids"])),
        total=len(bf16["ids"]),
    )


def serve_smoke(path, home, tok, cfg, device="cpu", bayes=False):
    """Compare actual loopback responses, including the streaming path, with batch-gen."""
    import http.client
    from concurrent.futures import ThreadPoolExecutor

    binary = BIN if device == "cpu" else cuda_check.SIM
    opts = ["--model", path, "--device", device, "--spec", "--threads", "4"]
    if bayes:
        opts.append("--bayes-guard")
    server = subprocess.Popen(
        [binary, "serve", *opts, "--host", "127.0.0.1", "--port", "0", "--model-name", "audit"],
        cwd=ROOT, stdout=subprocess.PIPE, text=True, encoding="utf-8",
    )
    try:
        # Keep startup bounded even when a test binary fails to bind or load.
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                line = pool.submit(server.stdout.readline).result(timeout=60).strip()
            except TimeoutError:
                server.kill()
                raise
        check(line.startswith("Listening on http://127.0.0.1:"), f"serve startup: {line}")
        port = int(line.rsplit(":", 1)[1])

        def request(endpoint, body=None, status=200, method=None, length=None):
            client = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            try:
                payload = None if body is None else json.dumps(body).encode()
                headers = {"Content-Type": "application/json"}
                if length is not None:
                    headers["Content-Length"] = str(length)
                client.request(method or ("POST" if body is not None else "GET"), endpoint, payload, headers)
                response = client.getresponse()
                check(response.status == status and response.getheader("Access-Control-Allow-Origin") == "*",
                      f"HTTP status or CORS: {endpoint}, {response.status}")
                if status == 204:
                    check(not response.read(), "nonempty preflight")
                    return
                if body and body.get("stream") and status == 200:
                    check(response.getheader("Content-Type").startswith("text/event-stream"), "SSE type")
                    events = []
                    while True:
                        frame = response.readline()
                        check(frame.startswith(b"data: ") and response.readline() == b"\n", "SSE framing")
                        if frame == b"data: [DONE]\n":
                            check(not response.read(), "trailing bytes after DONE")
                            return events
                        events.append(json.loads(frame[6:]))
                raw = response.read()
                check(len(raw) == int(response.getheader("Content-Length")), "HTTP body length")
                doc = json.loads(raw)
                if status >= 400:
                    check(doc["error"]["message"], "missing error details")
                return doc
            finally:
                client.close()

        chat_url, raw_url = "/v1/chat/completions", "/v1/completions"
        health = request("/health")
        check(health == dict(model="audit", status="ok", device=device, storage="q4_0"), "health")
        check(request("/v1/models")["data"][0]["id"] == "audit", "models")
        request(raw_url, status=204, method="OPTIONS")
        request("/missing", status=404)
        request(raw_url, {"prompt": "<|end|>"}, 400)
        request(raw_url, {}, 413, length=(1 << 20) + 1)
        if bayes:
            request(raw_url, {"prompt": "verify", "temperature": 0.1}, 400)
        messages = [dict(role="system", content="Reply."), dict(role="user", content="abc"),
                    dict(role="assistant", content="def"), dict(role="user", content="Write code")]
        chat_ids = data.chat_record(tok, messages, cfg.context, True)
        raw_ids = [0] + data.plain(tok, "Write code")
        sampling = {} if bayes else dict(temperature=1.2, top_p=0.95, seed=42)
        cases = [
            (chat_url, dict(messages=messages, **sampling), chat_ids),
            (raw_url, dict(prompt="Write code"), raw_ids),
        ]
        rows = [dict(ids=ids, max_tokens=16, **(sampling if url == chat_url else {}))
                for url, _, ids in cases]
        inp, out = home / "http-input.jsonl", home / "http-output.jsonl"
        inp.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
        run([binary, "batch-gen", *opts, "--in", inp, "--out", out,
             "--batch", "1", "--max-user-copy-run", "24"])
        baseline = [json.loads(row) for row in out.read_text(encoding="utf8").splitlines()]
        results = {}
        for (url, body, ids), expected in zip(cases, baseline, strict=True):
            body.update(model="audit", max_tokens=16)
            full = request(url, body)
            streamed = request(url, {**body, "stream": True, "stream_options": {"include_usage": True}})
            check(streamed[-1]["choices"] == [] and streamed[-1]["usage"] == full["usage"], "stream usage")
            single = full["choices"][0]
            choices = [e["choices"][0] for e in streamed[:-1]]
            if url == chat_url:
                check(choices[0]["delta"]["role"] == "assistant", "SSE role")
                text = single["message"]["content"]
                parts = [c["delta"].get("content", "") for c in choices]
            else:
                text = single["text"]
                parts = [c["text"] for c in choices]
            check("".join(parts) == text == expected["text"], "SSE, JSON or batch-gen mismatch")
            n = len(expected["ids"])
            check(full["usage"] == dict(prompt_tokens=len(ids), completion_tokens=n, total_tokens=len(ids) + n),
                  "wrong token usage")
            check(single["finish_reason"] == choices[-1]["finish_reason"], "SSE finish reason")
            check(full["timings"]["tok_s"] > 0, "missing HTTP metrics")
            results[url] = dict(sse_exact=True, batch_exact=True, usage=full["usage"],
                                content_events=sum(bool(part) for part in parts), utf8_bytes=len(text.encode()))
        check(any(r["content_events"] > 1 for r in results.values()), "empty SSE coverage")
        return dict(health=health, completions=results, errors=[400, 404, 413], preflight=True, bayes=bayes)
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        server.stdout.close()


def small_suite(home, check_adapter=False):
    cfg = small_config()
    tok, tok_path = tokenizer(home, cfg.vocab)
    m = make_model(cfg, 2251)
    src = save_source(home, m, tok_path, "bf16")
    fp = save_source(home, m, tok_path, "fp32")
    reports = {}
    refs = {}
    for mode in ("fp32", "bf16", "q8", "q4_0"):
        progress("Small synthetic model / " + mode)
        path, layout = make_image(home, fp if mode == "fp32" else src, tok_path, mode, m)
        ref = make_reference(m, tok, PROMPT, guards=True, rollback=True)
        refs[mode] = ref
        result = verify(path, home, ref)
        progress(
            f"  prefill Δ {result['max_abs_diff']:.3g}, LM Δ {result['lm_max_abs_diff']:.3g}, "
            f"MTP Δ {result['mtp_max_abs_diff']:.3g}; all 32 decode IDs match"
        )
        reports[mode] = dict(layout=layout, verify=result, cuda_sim=cuda_check.verify_sim(run, path, home))
        if mode in ("q8", "q4_0"):
            out = home / f"{mode}-cli.bin"
            run(
                [
                    sys.executable,
                    "-B",
                    ROOT / "export_kora_bin.py",
                    "--weights",
                    src,
                    "--tokenizer",
                    tok_path,
                    "--q4" if mode == "q4_0" else "--q8",
                    "--out",
                    out,
                ]
            )
            check(path.read_bytes() == out.read_bytes(), f"CLI and in-process {mode} exports differ")
            reports[mode]["export_cli_identical"] = True
        if mode in ("bf16", "q4_0"):
            reports[mode]["scalar"] = verify(path, home, ref, scalar=True)
            reports[mode]["avx2_or_scalar"] = verify(path, home, ref, no_wide=True)
        if mode == "q4_0":
            reports[mode]["batch"] = batch_checks(path, home, tok, m)
            reports[mode]["quantization"] = quantization_error(refs["bf16"], ref)
            reports[mode]["edges"] = check_q4_edges()
            reports[mode]["serve"] = serve_smoke(path, home, tok, cfg)
            reports[mode]["serve_cuda_sim"] = serve_smoke(path, home, tok, cfg, "cuda-sim")
            reports[mode]["serve_bayes"] = serve_smoke(path, home, tok, cfg, bayes=True)
        if mode == "bf16":
            natural = make_reference(m, tok, NATURAL, n=16)
            with torch.inference_mode():
                generated, counts = km.generate(m, NATURAL, 16, spec=True)
            check(
                generated == natural["ids"] and 0 < counts["accepted"] < counts["offered"],
                "expected both natural MTP decisions",
            )
            natural["spec_counts"] = [counts["accepted"], counts["offered"]]
            reports[mode]["natural_mtp"] = verify(path, home, natural)
            reports[mode]["natural_cuda_sim"] = cuda_check.verify_sim(run, path, home)
            reports[mode]["cuda_sim_batches"] = cuda_check.compare_batches(
                run, BIN, path, home, NATURAL, PROMPT
            )
            reports[mode]["batch"] = batch_checks(path, home, tok, m)
            reports[mode]["negative_tests"] = negative_tests(home, path, src, tok_path)
            if check_adapter:
                reports[mode]["benchmark_adapter"] = future_script_checks(path, home)
            result_chat = invoke(
                path,
                "chat",
                "--prompt",
                "Hello!",
                "--max-tokens",
                8,
                "--spec",
                "--bayes-guard",
                "--hide-think",
                "--stats",
            )
            check(json.loads(result_chat.stderr)["tokens"] > 0, "chat smoke")
            chat_loop = invoke(path, "chat", "--max-tokens", 4, stdin="hello\n/reset\nhello\n/quit\n")
            check(len(chat_loop.stdout.split("Kora > ")) == 3, "interactive chat reset")
            reports[mode]["chat"] = {"one_shot": True, "interactive_reset": True}
    reports["quantization"] = quantization_error(refs["bf16"], refs["q8"])
    return reports


@torch.inference_mode()
def full_batch_check(path, home, model, args):
    prompts = [
        [0, 10, 11, 12, 10, 11, 12, 13],
        PROMPT,
        [0, 8, 41, 12, 8, 41, 12, 0, 245],
        [0, 15, 232, 271, 113, 405, 86, 63, 23, 32767],
    ]
    rows = [dict(id=i, ids=x, stops=[]) for i, x in enumerate(prompts)]
    inp = home / "full-input.jsonl"
    inp.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    measured = []
    baseline = None
    for b, spec in [(1, False), (4, False), (4, True)]:
        out = home / f"full-{b}-{spec}.jsonl"
        p = invoke(
            path,
            "batch-gen",
            "--in",
            inp,
            "--out",
            out,
            "--batch",
            b,
            "--max-tokens",
            32,
            "--threads",
            args.threads,
            *(["--spec"] if spec else []),
        )
        data = [json.loads(s) for s in out.read_text(encoding="utf8").splitlines()]
        ids = [row["ids"] for row in data]
        check(len(data) == 4 and all(len(row) == 32 for row in ids), "full batch dimensions")
        if baseline is None:
            baseline = ids
        check(ids == baseline, "full-model batch divergence")
        measured.append(dict(batch=b, spec=spec, **json.loads(p.stderr)))
    check(km.generate(model, prompts[0], 32)[0] == baseline[0], "full batch vs Python")
    return dict(measured=measured, bit_exact=True, requests=len(rows), tokens=128)


@torch.inference_mode()
def python_speed(model, args):
    prefix = [0, 10, 11, 12, 10, 11, 12, 13]
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(args.threads)
        km.generate(model, prefix, 4)
        t0 = time.perf_counter()
        ids, stats = km.generate(model, prefix, args.tokens)
        elapsed = time.perf_counter() - t0
        return dict(
            tokens=len(ids),
            elapsed_s=elapsed,
            including_prefill_tok_s=len(ids) / elapsed,
            prompt_tokens=len(prefix),
            threads=args.threads,
            address_replays=stats["address_replays"],
        )
    finally:
        torch.set_num_threads(previous)


def full_suite(home, args):
    cfg = km.Config()
    progress("Full synthetic Kora-150M / tokenizer and checkpoint")
    tok, tok_path = tokenizer(home, cfg.vocab)
    m = make_model(cfg, 8251)
    total = sum(p.numel() for p in m.parameters())
    check(total == 189108388, "unexpected full model parameter count")
    source = save_source(home, m, tok_path, "bf16")
    reports = dict(parameters=total, config=dataclasses.asdict(cfg))
    for mode in ("bf16", "q8", "q4_0"):
        progress("Full Kora / " + mode + " / export and independent readback")
        path, layout = make_image(home, source, tok_path, mode, m)
        ref = make_reference(m, tok, PROMPT, n=32)
        result = verify(path, home, ref)
        progress(f"  prefill Δ {result['max_abs_diff']:.3g}, 32/32 greedy IDs verified")
        bench = json.loads(
            invoke(
                path,
                "bench",
                "--device",
                "cpu",
                "--max-tokens",
                args.tokens,
                "--repeat",
                args.repeat,
                "--threads",
                args.threads,
                "--spec",
            ).stdout
        )
        check(
            bench["bit_exact"] and bench["greedy"]["tok_s"] > 0 and bench["spec"]["tok_s"] > 0, "benchmark"
        )
        progress(f"  {bench['greedy']['tok_s']:.2f} greedy tok/s, {bench['spec']['tok_s']:.2f} spec tok/s")
        progress(f"  running batch=32 on 384-token continuations, {args.repeat} repeats")
        bulk = json.loads(
            invoke(
                path,
                "bench",
                "--device",
                "cpu",
                "--max-tokens",
                384,
                "--repeat",
                args.repeat,
                "--batch",
                32,
                "--threads",
                args.threads,
            ).stdout
        )
        check(bulk["greedy"]["tokens"] == 32 * 384 * args.repeat and bulk["tok_s"] > 0, "batch throughput")
        progress(f"  {bulk['tok_s']:.2f} aggregate greedy tok/s over {bulk['greedy']['tokens']} tokens")
        progress("  comparing four full-size lanes, eager CPU and CUDA-source CPU simulation")
        grouped = full_batch_check(path, home, m, args)
        short = make_reference(m, tok, [0, 12, 13, 12, 13, 0, 9], n=4)
        dump(home / "ref.json", short)
        sim = cuda_check.verify_sim(run, path, home)
        reports[mode] = dict(
            layout=layout, verify=result, benchmark=bench, batch32=bulk, batch=grouped, cuda_sim=sim
        )
        if mode == "bf16":
            bf16_ref = ref
            reports["pytorch_cpu_bf16_weights_fp32_compute"] = python_speed(m, args)
        else:
            reports[mode]["quantization"] = quantization_error(bf16_ref, ref)
        if mode == "q4_0":
            reports[mode]["serve"] = serve_smoke(path, home, tok, cfg)
            reports[mode]["scalar"] = verify(path, home, ref, scalar=True)
            reports[mode]["avx2_or_scalar"] = verify(path, home, ref, no_wide=True)
            check(layout["q4_groups"] > 0 and result["lm_max_abs_diff"] <= 0.02, "Q4_0 coverage")
            progress(f"  Q4_0 vs BF16 {reports[mode]['quantization']}")
        path.unlink()
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kora-dir", type=Path, default=ROOT.parent / "kora_150m")
    bayes = ROOT.parent / "kora_v2"
    parser.add_argument("--bayes-dir", type=Path,
                        default=bayes if bayes.is_dir() else ROOT.parent / "colab_v6_kora_v2")
    parser.add_argument("--quick", action="store_true", help="only the small model, no default report")
    parser.add_argument("--check-benchmark-adapter", action="store_true",
                        help="also check the optional benchmark runner against synthetic fixtures")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--linux-report", type=Path, help="attach an independently collected local Linux CPU result"
    )
    parser.add_argument("--cuda-home", type=Path, help="compiler directory for a build-only check")
    parser.add_argument(
        "--require-nvcc", action="store_true", help="require CUDA compilation, never run it"
    )
    args = parser.parse_args()
    check(
        0 < args.threads <= 256 and 1 <= args.tokens <= 2040 and 1 <= args.repeat <= 1000, "audit settings"
    )
    start = time.monotonic()
    import_references(args.kora_dir, args.bayes_dir)
    torch.set_num_threads(min(6, args.threads))
    torch.set_num_interop_threads(1)
    progress("Building and testing the native CPU release")
    flags = ["--release", "--locked", "--target-dir", TARGET]
    run(["cargo", "build", *flags])
    tests = run(["cargo", "test", *flags])
    run(["cargo", "clippy", *flags, "--all-targets", "--", "-D", "warnings"])
    summary = [s for s in tests.stdout.splitlines() if s.startswith("test result:")]
    check(summary and all("ok" in line for line in summary), "Rust tests")
    report = dict(
        phase="cpu-local",
        step=10,
        clippy_warnings_denied=True,
        synthetic=True,
        cloud_cu=0,
        gpu_executed=False,
        platform=platform.platform(),
        cpu=os.getenv("PROCESSOR_IDENTIFIER", platform.processor()),
        rustc=run(["rustc", "--version"]).stdout.strip(),
        cargo=run(["cargo", "--version"]).stdout.strip(),
        pytorch=torch.__version__,
        python=platform.python_version(),
        threads=args.threads,
        tests=summary,
        references={
            Path(m.__file__).name: sha(Path(m.__file__).read_bytes()) for m in (km, data, chat, train, bg)
        },
    )
    report["cpu_binary_sha256"] = sha(BIN.read_bytes())
    report["cpu_binary_bytes"] = BIN.stat().st_size
    machine = platform.machine().lower().replace("amd64", "x86_64")
    report["binary_platform"] = f"{platform.system().lower()}-{machine}"
    tracked = [
        ROOT / f
        for f in (
            "Cargo.toml",
            "Cargo.lock",
            "build.rs",
            "check_kora_rs_cpu.py",
            "export_kora_bin.py",
            "check_cuda_cpu.py",
            "run_kora_rs_colab.py",
        )
    ]
    if (ROOT / "pack_kora_rs.py").is_file():
        tracked.append(ROOT / "pack_kora_rs.py")
    for pattern in ("src/**/*.rs", "cuda/*.cu", "cuda/*.cuh", "cuda/*.h", "tests/*.cpp", "tests/*.rs"):
        tracked.extend(sorted(ROOT.glob(pattern)))
    report["source_sha256"] = {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in tracked}
    text_files = [*tracked, ROOT / "README.md"]
    cyrillic = sum("CYRILLIC" in unicodedata.name(c, "") for p in text_files
                   for c in p.read_text(encoding="utf-8"))
    check(cyrillic == 0, "unexpected Cyrillic characters in release files")
    report["text_check"] = dict(files=len(text_files), cyrillic_characters=cyrillic)
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            report["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if args.linux_report:
        linux = json.loads(args.linux_report.read_text(encoding="utf8"))
        linux_bin = TARGET / linux["target"] / "release/kora-rs"
        check(
            linux["target"] == "x86_64-unknown-linux-musl"
            and sha(linux_bin.read_bytes()) == linux["binary_sha256"],
            "Linux report refers to a different binary",
        )
        check(linux["batch_4_windows_exact"] and all(v["pass"] for v in linux["verify"]), "Linux checks")
        report["linux"] = linux
    progress("Checking CUDA signatures, linking if nvcc is present and building the CPU kernel simulator")
    report["cuda"] = cuda_check.build(run, args.cuda_home, args.require_nvcc)
    progress("Checking CPU memory access with sanitizers")
    report["cuda"]["sanitizer"] = cuda_check.sanitizer(run)
    with tempfile.TemporaryDirectory(prefix="kora-rs-audit-", dir=TARGET) as tmp:
        home = Path(tmp)
        report["small"] = small_suite(home, args.check_benchmark_adapter)
        progress("Configuration variants, BOS generation, semantic near-tie")
        report["variants"] = variant_suite(home)
        if not args.quick:
            report["full"] = full_suite(home, args)
    check(
        all(sha((ROOT / name).read_bytes()) == digest for name, digest in report["source_sha256"].items()),
        "source changed during the audit",
    )
    report["pass"] = True
    report["quick"] = args.quick
    report["elapsed_s"] = time.monotonic() - start
    if not args.quick or args.report:
        dump(args.report or TARGET.parent / "audit_step10.json", report)
    progress(f"PASS (CPU, {'small' if args.quick else 'full'}), {report['elapsed_s']:.2f} s")


if __name__ == "__main__":
    main()
