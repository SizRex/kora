"""Reproduce the local GPU audit with the Python standard library (3.11+)."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess as sp
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODES = ("bf16", "q8", "q4_0")
CPU_REFERENCE = {"bf16": 180.44, "q8": 351.19, "q4_0": 518.99}
MIB = 1024 * 1024


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def command(argv, env=None, timeout=300):
    run = sp.run(argv, capture_output=True, timeout=timeout, env=env, cwd=ROOT)
    if run.returncode:
        raise RuntimeError(run.stderr.decode("utf-8", "replace") + run.stdout.decode("utf-8", "replace"))
    return run.stdout


class WindowsCounter:
    """Sample English PDH counter names on localized Windows installations."""

    class Counter(ct.Structure):
        _fields_ = [("status", ct.c_uint32), ("value", ct.c_int64)]

    def __init__(self, path):
        class Item(ct.Structure):
            _fields_ = [("name", ct.c_wchar_p), ("value", WindowsCounter.Counter)]

        self.item = Item
        self.lib = ct.WinDLL("pdh")
        self.query = ct.c_void_p()
        self.counter = ct.c_void_p()
        check(self.lib.PdhOpenQueryW(None, 0, ct.byref(self.query)) == 0, "cannot open PDH")
        code = self.lib.PdhAddEnglishCounterW(
            self.query, path, 0, ct.byref(self.counter)
        )
        check(code == 0, f"GPU counter unavailable: {path}")

    def read(self):
        self.lib.PdhCollectQueryData(self.query)
        size = ct.c_uint32()
        count = ct.c_uint32()
        args = (self.counter, 0x1400, ct.byref(size), ct.byref(count))
        self.lib.PdhGetFormattedCounterArrayW(*args, None)
        data = ct.create_string_buffer(size.value)
        if self.lib.PdhGetFormattedCounterArrayW(*args, data):
            return {}
        items = ct.cast(data, ct.POINTER(self.item))
        return {i.name: i.value.value for i in items[: count.value] if i.value.status in (0, 1)}

    def close(self):
        self.lib.PdhCloseQuery(self.query)


def activity(before, after, duration, pid=None):
    # Running Time is cumulative in 100 ns units. Windows attributes paging
    # and model staging copies to System (PID 4). Track that DMA separately
    # so the upload itself cannot disqualify an otherwise quiet benchmark.
    external = system_copy = 0.0
    for name, value in after.items():
        if name.startswith(f"pid_{pid}_"):
            continue
        percent = (value - before.get(name, value)) / (duration * 100_000)
        if name.startswith("pid_4_") and "_engtype_Copy" in name:
            system_copy = max(system_copy, percent)
        else:
            external = max(external, percent)
    return external, system_copy


def timed_run(argv, engines=None):
    memory = None
    if os.name == "nt" and "vulkan" in argv:
        memory = WindowsCounter(r"\GPU Process Memory(*)\Dedicated Usage")
    load = None
    if engines:
        prior = engines.read()
        started = time.monotonic()
        load = (0.0, 0.0)
    peak = 0
    try:
        # Temporary files also prevent a full pipe from blocking process exit.
        with tempfile.TemporaryFile(dir=ROOT / "target") as out, tempfile.TemporaryFile(dir=ROOT / "target") as err:
            with sp.Popen(argv, cwd=ROOT, stdout=out, stderr=err) as proc:
                end = time.monotonic() + 300
                while proc.poll() is None:
                    if time.monotonic() > end:
                        proc.kill()
                        raise TimeoutError("GPU benchmark timed out")
                    if memory:
                        samples = memory.read()
                        peak = max(peak, sum(v for k, v in samples.items() if k.startswith(f"pid_{proc.pid}_")))
                    if engines and time.monotonic() - started >= 0.2:
                        current = engines.read()
                        now = time.monotonic()
                        if prior and current:
                            sample = activity(prior, current, now - started, proc.pid)
                            load = tuple(map(max, load, sample))
                            prior, started = current, now
                    time.sleep(0.01)
                if engines and time.monotonic() - started >= 0.05:
                    current = engines.read()
                    sample = activity(prior, current, time.monotonic() - started, proc.pid)
                    load = tuple(map(max, load, sample))
                if proc.returncode:
                    err.seek(0)
                    raise RuntimeError(err.read().decode("utf-8", "replace"))
                out.seek(0)
                data = json.load(out)
    finally:
        if memory:
            memory.close()
    if memory:
        check(peak > 0, "no GPU process samples")
    return data, peak / MIB if peak else None, load


def uncontended(argv, quiet):
    if not quiet:
        return timed_run(argv)
    engines = WindowsCounter(r"\GPU Engine(*)\Running Time")
    deadline = time.monotonic() + 300
    try:
        # Select a window by independent GPU counters only, never by token rate.
        while time.monotonic() < deadline:
            start = time.monotonic()
            before = engines.read()
            time.sleep(0.5)
            after = engines.read()
            if not before or not after or activity(before, after, time.monotonic() - start)[0] > 10:
                continue
            data, peak, load = timed_run(argv, engines)
            if load[0] <= 10:
                return data, peak, load
            print(f"Other GPU activity reached {load[0]:.1f}%, waiting for a quiet interval", flush=True)
        raise TimeoutError("no quiet GPU window in five minutes")
    finally:
        engines.close()


def rates(data, mode, batch, tokens, peak=None, load=None):
    rows = data[mode]["runs"]
    check(len(rows) == 3 and all(r["tokens"] == batch * tokens for r in rows), "incomplete run")
    speeds = [r["tok_s"] for r in rows]
    metrics = {
        "batch": batch,
        "max_tokens_per_lane": tokens,
        "prompt_tokens_per_lane": data["prompt_tokens"],
        "repeat": len(rows),
        "mean_tok_s": statistics.mean(speeds),
        "median_tok_s": statistics.median(speeds),
        "aggregate_tok_s": data[mode]["tok_s"],
        "runs": rows,
    }
    if load is not None:
        metrics["other_process_max_engine_percent"], metrics["system_copy_max_percent"] = load
    if "gpu" in data:
        metrics["gpu"] = data["gpu"]
        metrics["peak_dedicated_mib"] = peak
        metrics["warmup"] = data["warmup"]
        check(data["gpu"]["backend"] == "Vulkan", "benchmark did not execute Vulkan")
        traffic = data["gpu"]["last_request"]
        cycles = tokens - rows[-1]["accepted"] if batch == 1 else tokens
        check(traffic["decode_submissions"] == cycles, "unexpected decode submission count")
        check(traffic["decode_readback_bytes"] == 4 * batch * cycles, "unexpected decode readback")
    if mode == "spec":
        check(data["bit_exact"] is True, "speculative output differs")
        metrics["bit_exact"] = True
    return metrics


def bench(exe, model, batch, tokens, spec=False, quiet=False):
    args = [
        exe, "bench", "--model", model, "--device", "vulkan", "--batch", str(batch),
        "--max-tokens", str(tokens), "--repeat", "3",
    ]
    if spec:
        args.append("--spec")
    data, peak, load = uncontended(args, quiet)
    return rates(data, "spec" if spec else "greedy", batch, tokens, peak, load)


def throughput(exe, model, mode, quiet=False):
    cpu, _, load = uncontended([
        exe, "bench", "--model", model, "--device", "cpu", "--threads", "8",
        "--batch", "1", "--max-tokens", "64", "--repeat", "3",
    ], quiet)
    runs = {
        "cpu_b1": rates(cpu, "greedy", 1, 64, load=load),
        "gpu_b1": bench(exe, model, 1, 64, quiet=quiet),
        "gpu_b1_spec": bench(exe, model, 1, 64, True, quiet),
        "gpu_b32": bench(exe, model, 32, 384, quiet=quiet),
        "published_cpu_b1_tok_s": CPU_REFERENCE[mode],
    }
    median = runs["gpu_b1"]["median_tok_s"]
    runs["speedup_vs_published_cpu"] = median / CPU_REFERENCE[mode]
    runs["speedup_vs_live_cpu"] = median / runs["cpu_b1"]["median_tok_s"]
    return runs


def serve(exe, model):
    with sp.Popen(
        [exe, "serve", "--device", "vulkan", "--host", "127.0.0.1", "--port", "0",
         "--model", model, "--model-name", "kora-150m", "--spec"],
        cwd=ROOT, stdout=sp.PIPE, stderr=sp.PIPE,
    ) as proc:
        try:
            line = proc.stdout.readline().decode().strip()
            if not line.startswith("Listening on http://127.0.0.1:"):
                raise RuntimeError(f"server failed to start: {line}")

            def http(path, data=None):
                req = Request(
                    line.removeprefix("Listening on ") + path,
                    data=None if data is None else json.dumps(data).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=60) as response:
                    check(response.status == 200, "HTTP error")
                    return response.read()

            health = json.loads(http("/health"))
            models = json.loads(http("/v1/models"))
            check(health["status"] == "ok" and health["device"] == "vulkan", "wrong health response")
            check(models["data"][0]["id"] == "kora-150m", "wrong model")
            path = "/v1/chat/completions"
            comparisons = []
            for sampler in [{}, {"seed": 42, "temperature": 1.2, "top_p": 0.95}]:
                data = {
                    "messages": [{"role": "user", "content": "Write code for abcabcabc."}],
                    "model": "kora-150m", "max_tokens": 32, "timings": False, **sampler,
                }
                full = json.loads(http(path, data))
                sse = http(path, dict(data, stream=True))
                check(sse.endswith(b"data: [DONE]\n\n"), "missing stream terminator")
                events = [
                    json.loads(e[6:]) for e in sse.splitlines()
                    if e.startswith(b"data: ") and e != b"data: [DONE]"
                ]
                parts = [e["choices"][0]["delta"].get("content", "") for e in events]
                expected = full["choices"][0]["message"]["content"].encode()
                check(b"".join(s.encode() for s in parts) == expected, "SSE content drift")
                check(events[-1]["usage"] == full["usage"], "SSE token count drift")
                reason = full["choices"][0]["finish_reason"]
                check(events[-1]["choices"][0]["finish_reason"] == reason, "SSE finish reason drift")
                comparisons.append({
                    "sampling": sampler, "content_bytes_equal": True, "length_bytes": len(expected),
                    "content_sha256": hashlib.sha256(expected).hexdigest(),
                    "usage": full["usage"], "finish_reason": reason, "events": len(events),
                })
            check(any(x["length_bytes"] > 0 for x in comparisons), "empty HTTP test")
            return {"health": health, "models": models, "chat_completions": comparisons}
        finally:
            proc.terminate()
            proc.wait(timeout=10)


def batched_parity(exe, model, batch, seeded):
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
        path = Path(tmp)
        prompt_file = path / "in.jsonl"
        requests = []
        for i in range(batch):
            n = 4 + i % 17
            prefix = [0] + [10 + (i * 13 + j % 4) % 192 for j in range(n)]
            if i % 3 == 2:
                prefix[n // 2] = 0
            record = {"id": i, "ids": prefix, "stops": [], "max_tokens": 32 - i % 7}
            if seeded and i % 5:
                record.update(temperature=0.8 + (i % 3) * 0.2, top_p=[0.6, 0.95, 1][i % 3], seed=2**64 - 1 - i)
            requests.append(record)
        prompt_file.write_text("".join(json.dumps(r) + "\n" for r in requests), encoding="utf-8")
        outputs = []
        for device, spec in [("cpu", False), ("vulkan", False), ("vulkan", True)]:
            dst = path / f"out-{device}-{spec}.jsonl"
            command([
                exe, "batch-gen", "--model", model, "--device", device,
                "--in", prompt_file, "--out", dst, "--batch", str(batch),
                *(["--spec"] if spec else []),
            ])
            rows = [json.loads(line) for line in dst.read_bytes().splitlines()]
            check(len(rows) == batch, "dropped lane")
            check(all(r["id"] == i and len(r["ids"]) == requests[i]["max_tokens"] for i, r in enumerate(rows)),
                  "wrong output length or order")
            outputs.append([r["ids"] for r in rows])
        for i, (cpu, gpu, spec) in enumerate(zip(*outputs)):
            check(cpu == gpu == spec, f"batch {batch}, lane {i}: token mismatch")
        widths = []
        if seeded and model.parent.name == "full" and model.stem == "q8":
            # A real, near-boundary draw in lane 7 previously changed when
            # switching from a single projection to a multi-row register tile.
            widths = [1, 2, 3, 4, 5, 7, 8, 16]
            probe = requests[7]
            for width in widths:
                prompt_file.write_text((json.dumps(probe) + "\n") * width, encoding="utf-8")
                for spec in (False, True):
                    dst = path / f"repeat-{width}-{spec}.jsonl"
                    command([
                        exe, "batch-gen", "--model", model, "--device", "vulkan",
                        "--in", prompt_file, "--out", dst, "--batch", str(width),
                        *(["--spec"] if spec else []),
                    ])
                    replay = [json.loads(r)["ids"] for r in dst.read_bytes().splitlines()]
                    check(replay == [outputs[0][7]] * width, f"seeded replay drift at batch {width}")
        return {
            "batch": batch, "ragged": True, "mixed_sampling": seeded, "cpu_gpu_spec_equal": True,
            "seeded_replay_widths": widths,
            "tokens": sum(map(len, outputs[0])),
            "ids_sha256": hashlib.sha256(json.dumps(outputs[0]).encode()).hexdigest(),
        }


def full_context(exe, model):
    # Exercise both sides of the prefill tile and sparse-selection boundaries.
    lengths = [63, 64, 65, 128, 510, 550, 2040]
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
        path = Path(tmp)
        rows = []
        for n in lengths:
            prompt = [0] + [10 + (i * 13 + n) % 281 for i in range(1, n)]
            prompt[31] = 0
            rows.append({"ids": prompt, "max_tokens": 8, "stops": []})
        prompts = path / "in.jsonl"
        prompts.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        ids = []
        for device, spec in [("cpu", False), ("vulkan", False), ("vulkan", True)]:
            out = path / f"long-{device}-{spec}.jsonl"
            command([
                exe, "batch-gen", "--model", model, "--device", device, "--in", prompts,
                "--out", out, "--batch", "1", *(["--spec"] if spec else []),
            ])
            ids.append([json.loads(r)["ids"] for r in out.read_bytes().splitlines()])
        check(len(ids[0]) == len(lengths) and all(len(r) == 8 for r in ids[0]), "short context test")
        check(ids[0] == ids[1] == ids[2], "long context drift")
        return {"prompt_lengths": lengths, "output_tokens": 8, "cpu_gpu_spec_equal": True}


def verify(exe, model, backend="vulkan", reference=None, env=None):
    data = json.loads(command([
        exe, "verify", "--model", model, "--device", "gpu" if backend == "dx12" else "vulkan",
        "--max-tokens", "32", *(["--ref", reference] if reference else []),
    ], env))
    check(data["pass"] and data["backend"] == backend and data["matched_tokens"] == 32, "wrong backend or parity")
    check(data["spec_bit_exact"] and data["sampling"]["cpu_exact"] and data["sampling"]["spec_bit_exact"],
          "sampling or speculative failure")
    for mode in ["rollback", "guarded_rollback"]:
        record = data[mode]
        check(record["bit_exact"] and record["accepted"] and record["rejected"], "missing rollback branch")
    check(max(data[k] for k in ("lm_max_abs_diff", "max_abs_diff", "mtp_max_abs_diff")) <= 1e-4, "logit drift")
    return data


def cli_checks(exe, model):
    row = [
        exe, "generate", "--model", model, "--base", "--prompt", "abcabcabc",
        "--max-tokens", "16", "--no-stops", "--temperature", "1.2", "--top-p", "0.95", "--seed", "42",
    ]
    baseline = command(row + ["--device", "cpu"])
    for device in ["gpu", "vulkan", "auto"]:
        check(command(row + ["--device", device, "--spec"]) == baseline, f"{device} generate output mismatch")
    bench_args = [exe, "bench", "--model", model, "--device", "auto", "--max-tokens", "4"]
    native = json.loads(command(bench_args))
    check(native["device"] == "vulkan", "auto did not select Vulkan")
    fallback = json.loads(command(bench_args, dict(os.environ, WGPU_BACKEND="gl")))
    check(fallback["device"] == "cpu", "auto did not fall back to CPU")
    return {"auto": native["device"], "no_compatible_gpu": fallback["device"],
            "generate_stdout_equal": True, "generate_sha256": hashlib.sha256(baseline).hexdigest()}


def cpu_name():
    if os.name == "nt":
        import winreg
        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return winreg.QueryValueEx(handle, "ProcessorNameString")[0].strip()
    return platform.processor()


def build_checks(cuda, cpu_exe, cpu_tree):
    jobs = [
        ["fmt", "--all", "--", "--check"],
        ["test"], ["test", "--features", "vulkan"],
        ["clippy", "--features", "vulkan", "--", "-D", "warnings"],
        ["build", "--release", "--features", "gpu"],
        ["build", "--release", "--features", "vulkan"],
        ["build", "--release"],
    ]
    if cuda:
        jobs.extend([
            ["test", "--features", "cuda-sim"], ["test", "--features", "cuda"],
            ["check", "--features", "gpu,cuda"], ["check", "--features", "gpu,cuda-sim"],
        ])
    results = {}
    for args in jobs:
        label = "cargo " + " ".join(args)
        print(label, flush=True)
        out = command(["cargo", *args], timeout=900)
        results[label] = {"pass": True}
        if args[0] == "test":
            results[label]["passed"] = sum(map(int, re.findall(rb"test result: ok\. (\d+) passed", out)))
    tree = command(["cargo", "tree", "--locked", "--prefix", "none"])
    check(b"wgpu" not in tree and b"pollster" not in tree and b"bytemuck" not in tree, "GPU dependency leak")
    results["default_gpu_dependencies"] = False
    target = ROOT / os.environ.get("CARGO_TARGET_DIR", "target")
    current = target / "release" / ("kora-rs.exe" if os.name == "nt" else "kora-rs")
    results["default_executable_bytes"] = current.stat().st_size
    if cpu_exe:
        size = cpu_exe.stat().st_size
        check(current.stat().st_size == size, "default binary size changed")
        results["original_executable_bytes"] = size
    if cpu_tree:
        def normalized(text):
            lines = text.splitlines()
            lines[0] = lines[0].split(" (")[0]
            return "\n".join(lines)
        actual = normalized(command(["cargo", "tree", "--locked"]).decode("utf-8"))
        check(actual == normalized(cpu_tree.read_text(encoding="utf-8-sig")), "default dependency drift")
        results["default_tree_matches_original"] = True
        results["default_tree_sha256"] = hashlib.sha256(actual.encode()).hexdigest()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True, help="directory with small and full subdirectories")
    parser.add_argument("--exe", type=Path, required=True, help="GPU-enabled executable outside the Cargo target tree")
    parser.add_argument("--out", type=Path, default=ROOT / "audit_vulkan.json")
    parser.add_argument("--step10-references", action="store_true", help="also check the original Step 10 PyTorch dumps")
    parser.add_argument("--build-checks", action="store_true")
    parser.add_argument("--quiet-gpu", action="store_true", help="on Windows require low external GPU activity during timing")
    parser.add_argument("--original-cpu-exe", type=Path, help="compare CPU-only executable sizes")
    parser.add_argument("--original-cpu-tree", type=Path, help="compare default cargo tree output")
    parser.add_argument("--cuda-tests", action="store_true", help="also run CUDA and cuda-sim tests using an installed toolkit")
    args = parser.parse_args()
    if args.quiet_gpu and os.name != "nt":
        parser.error("--quiet-gpu needs Windows GPU Engine counters")
    exe = args.exe.resolve(strict=True)
    models = args.models.resolve(strict=True)
    (ROOT / "target").mkdir(exist_ok=True)
    report = {
        "platform": platform.platform(), "architecture": platform.machine(), "cpu": cpu_name(),
        "rustc": command(["rustc", "--version"]).decode().strip(),
        "executable": {"file": exe.name, "sha256": digest(exe), "bytes": exe.stat().st_size},
        "local_only": True, "cloud_compute_units": 0,
        "workload": {
            "description": "KORA1 Step 10 synthetic fixtures, 189108388 parameters in the full model",
            "published_cpu": "Ryzen 7 9800X3D, eight threads, AVX-512, Step 10 README",
            "timing": "Wall-clock decode including submission, token readback and host accounting, excluding warmup and prefill",
            "rates": "Aggregate output tokens across all lanes per second. Arithmetic mean and median of three independent timed runs.",
            "memory": "Peak process dedicated GPU memory sampled every 10 ms via Windows PDH. Resident buffers are exact allocated byte counts excluding driver and host staging.",
            "parity": "20 prompt positions plus the next 31 prefixes. All LM, mixed and draft vocabulary scores compared with the same-format CPU model.",
        },
        "parity": {}, "batch_checks": {}, "benchmarks": {}, "http": {}, "fixtures": {},
    }
    if args.quiet_gpu:
        report["workload"]["selection"] = (
            "Require a 0.5 s sample at no more than 10% external GPU activity before each command. "
            "Retry if another process exceeds 10% on any GPU engine during measurement. "
            "Sample Windows PDH running times approximately every 200 ms. Track Windows System copy engines "
            "separately because they include model uploads. Token rates do not affect selection."
        )
    if args.build_checks or args.cuda_tests:
        report["build_checks"] = build_checks(args.cuda_tests, args.original_cpu_exe, args.original_cpu_tree)
        check(digest(exe) == report["executable"]["sha256"], "build replaced the audited executable")
    for size in ["small", "full"]:
        report["parity"][size] = {}
        for mode in MODES:
            print("Verifying", size, mode, flush=True)
            model = models / size / (mode + ".bin")
            key = f"{size}/{mode}"
            report["fixtures"][key] = {"sha256": digest(model), "bytes": model.stat().st_size}
            ref = None
            if args.step10_references:
                if mode == "q4_0":
                    ref = model.parent / "ref.json"
                elif size == "small":
                    ref = model.parent / f"reference-{mode}.json"
            report["parity"][size][mode] = verify(exe, model, reference=ref)
            report["batch_checks"][key] = [
                batched_parity(exe, model, 16, True), batched_parity(exe, model, 32, False)
            ]
    report["cli"] = cli_checks(exe, models / "small" / "q4_0.bin")
    report["full_context_q4_0"] = full_context(exe, models / "full" / "q4_0.bin")
    for mode in MODES:
        model = models / "full" / (mode + ".bin")
        report["http"][mode] = serve(exe, model)
    if os.name == "nt":
        report["dx12"] = {}
        for mode in MODES:
            model = models / "full" / (mode + ".bin")
            report["dx12"][mode] = verify(exe, model, backend="dx12", env=dict(os.environ, WGPU_BACKEND="dx12"))
    report["vulkan_shared_reduction"] = verify(
        exe, models / "full" / "q4_0.bin", env=dict(os.environ, KORA_GPU_SHARED="1")
    )
    for mode in MODES:
        print("Benchmarking", mode, flush=True)
        report["benchmarks"][mode] = throughput(exe, models / "full" / (mode + ".bin"), mode, args.quiet_gpu)
    report["pass"] = True
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=True) + "\n", encoding="utf-8")
    print("All checks passed")


if __name__ == "__main__":
    main()
