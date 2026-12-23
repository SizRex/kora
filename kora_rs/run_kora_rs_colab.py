"""Run INSIDE an already provisioned disposable Linux /content runtime.

This program never connects to or manages a notebook session. All models and
benchmark inputs must already be on disk. A dry run performs no GPU operations.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
EXPECTED = {"human": 164, "mbpp": 500}
STOPS = [0, 1, 2, 3, 4, 5]


def require(test, message):
    if not test:
        raise ValueError(message)


def args_for(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--keep-forever",
        required=True,
        action="store_true",
        help="acknowledge that this script leaves the existing runtime untouched",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="already exported KORA1 image")
    source.add_argument("--weights", type=Path, help="local model_bf16.pt to export first")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--human", "--humaneval", type=Path, help="local HumanEval test JSONL")
    p.add_argument("--mbpp", type=Path, help="local MBPP full test JSONL")
    p.add_argument(
        "--kora-dir",
        type=Path,
        default=ROOT.parent / "kora_150m",
        help="reference directory containing kora_sandbox.py",
    )
    p.add_argument("--out", type=Path, default=Path("/content/kora-rs-results"))
    p.add_argument("--cuda-arch", default=os.environ.get("KORA_CUDA_ARCH", "auto"),
                   help="auto selects the GPU capability and compatible nvcc target in build.rs")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--bench-tokens", type=int, default=128)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--limit", type=int, help="explicit partial benchmark per dataset")
    p.add_argument("--spec", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bayes-guard", action="store_true")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--generation-only", action="store_true", help="write completions, do not judge")
    p.add_argument("--bench-only", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the plan only; works on CPU")
    a = p.parse_args(argv)
    require(re.fullmatch(r"auto|[1-9][0-9]{1,2}", a.cuda_arch), "invalid CUDA architecture")
    require(a.weights is None or a.tokenizer, "--weights requires --tokenizer")
    require(a.bench_only or (a.human and a.mbpp), "supply both local JSONL files or --bench-only")
    require(1 <= a.batch <= 64 and min(a.max_tokens, a.bench_tokens, a.repeat) > 0, "invalid dimensions")
    require(a.limit is None or a.limit > 0, "invalid --limit")
    return a


def gpu_target(requested, run=subprocess.run):
    """Expose the GPU choice to Cargo's cache. build.rs checks portable nvcc targets."""
    if requested != "auto":
        return requested
    try:
        result = run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
                     timeout=10, check=True, text=True, capture_output=True)
    except (OSError, subprocess.SubprocessError):
        return "auto"
    values = [int(m[1] + m[2]) for line in result.stdout.splitlines()
              if (m := re.fullmatch(r"([1-9][0-9]?)\.([0-9])", line.strip()))]
    return str(min(values)) if values else "auto"


def load_image(path):
    from tokenizers import Tokenizer

    with path.open("rb") as f:
        magic, version, js, size, nt, checksum = struct.unpack("<8sIIQQ32s", f.read(64))
        require(magic == b"KORA1\0\0\0" and version == 1 and size == path.stat().st_size, "invalid KORA1")
        require(hashlib.file_digest(f, "sha256").digest() == checksum, "invalid model checksum")
        f.seek(64)
        header = json.loads(f.read(js))
        f.seek(64 + ((js + 63) & ~63))
        tok = f.read(nt)
        require(hashlib.sha256(tok).hexdigest() == header["tokenizer_sha256"], "tokenizer checksum")
    return header["config"], Tokenizer.from_str(tok.decode()), checksum.hex()


def read_rows(path, name, limit):
    rows = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]
    require(
        len(rows) == EXPECTED[name] or limit is not None, f"expected {EXPECTED[name]} records for {name}"
    )
    rows = rows[:limit]
    require(
        rows and len(set(str(row["task_id"]) for row in rows)) == len(rows),
        f"empty or duplicate {name} rows",
    )
    return rows


def task(name, row, tokenizer, context, room, chat):
    def plain(text):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        require(all(i >= 8 for i in ids), "reserved token in code prompt")
        return ids

    if name == "human":
        prompt = row["prompt"]
        text = "Complete this Python function. Return Python only.\n" + prompt
        tests = row["test"] + "\ncheck(" + row["entry_point"] + ")\n"
        raw = prompt
    else:
        text = row["text"] + "\n" + "\n".join(row["test_list"])
        prompt = "# " + row["text"].strip().replace("\n", "\n# ") + "\n"
        tests = (row.get("test_setup_code") or "") + "\n" + "\n".join(row["test_list"]) + "\n"
        raw = "# " + text.replace("\n", "\n# ") + "\n"
    if chat:
        ids = [0, 3] + plain(text) + [5, 4]
        if len(ids) > context:
            ids = [0] + plain(text)[-(context - 2) :] + [4]
    else:
        ids = [0] + plain(raw)
    prefix = ids[-(context - room) :]
    return dict(task_id=row["task_id"], ids=prefix, stops=STOPS), prompt, tests


def extract(text, prompt, name):
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].removeprefix("\n")
    elif "<think>" in text:
        return ""
    match = re.search(r"\x60{3}(?:python)?\s*\n(.*?)(?:\x60{3}|\Z)", text, re.S)
    if match:
        text = match.group(1)
    text = text.split("\nif __name__")[0].split("\nassert ")[0]
    if name == "human" and not re.match(r"^(def |from |import |class )", text.lstrip()):
        text = prompt + re.split(r"\n(?=def |class |from |import |#)", text)[0]
    return text


def load_sandbox(folder):
    spec = importlib.util.spec_from_file_location("kora_sandbox", folder / "kora_sandbox.py")
    if not spec or not spec.loader:
        raise RuntimeError("kora_sandbox.py is required for pass@1")
    sandbox = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sandbox)
    checks = sandbox.self_test()
    require(
        [r["status"] for r in checks] == ["pass", "fail", "timeout"]
        and all(r["backend"] == "linux-seccomp" for r in checks),
        "sandbox self-test failed",
    )
    return sandbox


def process(cmd, *, cwd=ROOT, env=None, capture=False):
    return subprocess.run(
        list(map(str, cmd)),
        check=True,
        cwd=cwd,
        env=env,
        text=True,
        encoding="utf8",
        capture_output=capture,
    )


def evaluate(name, rows, a, binary, common, tok, cfg, sandbox):
    room = min(a.max_tokens, cfg["context"] // 2)
    tasks = [task(name, row, tok, cfg["context"], room, a.chat) for row in rows]
    inp = a.out / f"{name}-prompts.jsonl"
    out = a.out / f"{name}-answers.jsonl"
    # Stable length ordering reduces padding/idle lanes. Task IDs preserve the original order.
    prompts = sorted((t[0] for t in tasks), key=lambda r: len(r["ids"]))
    inp.write_text("".join(json.dumps(p) + "\n" for p in prompts), encoding="utf8")
    t0 = time.perf_counter()
    # kora_eval.code_score uses STOPS and no chat echo penalty for either format.
    result = process(
        [
            binary,
            "batch-gen",
            *common,
            "--in",
            inp,
            "--out",
            out,
            "--batch",
            a.batch,
            "--max-tokens",
            room,
            "--max-user-copy-run",
            0,
        ],
        capture=True,
    )
    generation_s = time.perf_counter() - t0
    answers = [json.loads(line) for line in out.read_text(encoding="utf8").splitlines()]
    require(
        [r["task_id"] for r in answers] == [r["task_id"] for r in prompts], "lost or reordered requests"
    )
    by_id = {r["task_id"]: r for r in answers}
    stats = dict(
        n=len(tasks),
        generation_s=generation_s,
        generation=json.loads(result.stderr.strip().splitlines()[-1]),
        full_split=len(tasks) == EXPECTED[name],
        answers=str(out),
        pass1=None,
    )
    if sandbox is not None:
        counts = Counter()
        t0 = time.perf_counter()
        with (a.out / f"{name}-verdicts.jsonl").open("w", encoding="utf8") as f:
            for request, prompt, tests in tasks:
                answer = by_id[request["task_id"]]
                code = extract(answer["text"], prompt, name)
                verdict = sandbox.judge(code, tests)
                counts[verdict["status"]] += 1
                f.write(json.dumps({"task_id": request["task_id"], **verdict}) + "\n")
        stats.update(
            status=dict(counts), pass1=counts["pass"] / len(tasks), judge_s=time.perf_counter() - t0
        )
    return stats


def smoke(binary, common, a):
    """Check graphs, greedy, MTP and different lane counts on the supplied artifact."""
    inp = a.out / "smoke.jsonl"
    samples = [[0, 33, 41, 33, 41], [0, 90, 0, 21, 21], [0, 3, 11, 12, 5, 4], [0, 100, 25, 100, 25, 11]]
    inp.write_text(
        "".join(json.dumps(dict(id=i, ids=row, stops=[])) + "\n" for i, row in enumerate(samples)),
        encoding="utf8",
    )
    base = [x for x in common if x not in ("--spec", "--cuda-graph")]
    expected = None
    tests = []
    for desc, device, batch, opts in [
        ("cpu", "cpu", 1, []),
        ("cuda-serial", "cuda", 1, []),
        ("cuda-batch", "cuda", 4, []),
        ("cuda-requested", "cuda", 4, ["--spec"] * a.spec + ["--cuda-graph"] * a.cuda_graph),
    ]:
        cmd = [
            binary,
            "batch-gen",
            *base,
            "--in",
            inp,
            "--out",
            a.out / f"smoke-{desc}.jsonl",
            "--max-tokens",
            16,
            "--batch",
            batch,
            *opts,
        ]
        cmd[cmd.index("--device") + 1] = device
        process(cmd)
        actual = [
            json.loads(line)["ids"] for line in (a.out / f"smoke-{desc}.jsonl").read_text().splitlines()
        ]
        require(len(actual) == 4 and all(len(row) == 16 for row in actual), "incomplete parity run")
        if expected is None:
            expected = actual
        require(actual == expected, f"{desc} differs from CPU; refusing to score this run")
        tests.append(desc)
    return dict(exact=True, paths=tests, tokens_per_path=64)


def main(argv=None):
    a = args_for(argv)
    a.out = a.out.resolve()
    build = ["cargo", "build", "--release", "--locked", "--features", "cuda"]
    model = a.model or a.out / "kora.bin"
    common = ["--device", "cuda", "--model", model]
    if a.spec:
        common.append("--spec")
    if a.cuda_graph:
        common.append("--cuda-graph")
    if a.bayes_guard:
        common.append("--bayes-guard")
    if a.dry_run:
        print(
            json.dumps(
                dict(
                    build=build,
                    cuda_arch=a.cuda_arch,
                    common=list(map(str, common)),
                    batches=[1, a.batch],
                    datasets=[] if a.bench_only else [str(a.human), str(a.mbpp)],
                    keep_forever=True,
                    launched=False,
                ),
                indent=2,
            )
        )
        return
    require(
        sys.platform.startswith("linux") and Path.cwd().resolve() == Path("/content"),
        "run inside an already provisioned disposable Linux /content runtime",
    )
    require(
        a.out.resolve().is_relative_to("/content") and a.out.resolve() != Path("/content"),
        "output must be under /content",
    )
    require(
        shutil.which("cargo") is not None and shutil.which("nvcc") is not None,
        "a local Rust toolchain and CUDA toolkit must already be available",
    )
    a.out.mkdir(parents=True, exist_ok=True)
    if a.weights:
        process(
            [
                sys.executable,
                "-B",
                ROOT / "export_kora_bin.py",
                "--weights",
                a.weights.resolve(),
                "--tokenizer",
                a.tokenizer.resolve(),
                "--out",
                model.resolve(),
            ]
        )
    cfg, tok, digest = load_image(model)
    require(not a.spec or cfg["mtp"], "use --no-spec for an artifact without MTP")
    datasets = (
        {} if a.bench_only else {name: read_rows(getattr(a, name), name, a.limit) for name in EXPECTED}
    )
    sandbox = None if a.generation_only or a.bench_only else load_sandbox(a.kora_dir)
    t0 = time.perf_counter()
    env = {**os.environ, "KORA_CUDA_ARCH": gpu_target(a.cuda_arch), "CARGO_TARGET_DIR": str(ROOT / "target")}
    if not env.get("CUDA_HOME"):
        env["CUDA_HOME"] = str(Path(shutil.which("nvcc")).resolve().parent.parent)
    process(build, env=env)
    binary = ROOT / "target/release/kora-rs"
    report = dict(
        model_payload_sha256=digest,
        cuda_arch=a.cuda_arch,
        requested_sm=env["KORA_CUDA_ARCH"],
        build_s=time.perf_counter() - t0,
        keep_forever=True,
        spec=a.spec,
        graph=a.cuda_graph,
        bayes=a.bayes_guard,
        chat=a.chat,
        bench={},
        tasks={},
    )
    common[common.index("--model") + 1] = model.resolve()
    report["parity"] = smoke(binary, common, a)
    for batch in sorted({1, a.batch}):
        p = process(
            [
                binary,
                "bench",
                *common,
                "--batch",
                batch,
                "--repeat",
                a.repeat,
                "--max-tokens",
                a.bench_tokens,
            ],
            capture=True,
        )
        report["bench"][batch] = json.loads(p.stdout)
        print(json.dumps(report["bench"][batch]), flush=True)
    for name, rows in datasets.items():
        report["tasks"][name] = evaluate(name, rows, a, binary, common, tok, cfg, sandbox)
        print(json.dumps(report["tasks"][name]), flush=True)
    (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
