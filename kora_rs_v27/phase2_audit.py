"""Reproducible CPU qualification for the native batch, KoraFlash and server paths."""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import sys
import tempfile
import time

import numpy as np
import torch

import export_kora_v27 as kora
from phase2_http import http_check, tokenizer_check
from phase2_interop import interop

BATCHES = (1, 8, 16, 32)
FAMILIES = ("pilot", "synthetic")


def export_record(path, reference):
    with path.open("rb") as f:
        magic, version, n, base, size, digest = kora.PREFIX.unpack(f.read(64))
        header = json.loads(f.read(n))
        f.seek(64)
        actual = hashlib.file_digest(f, "sha256").digest()
    if (magic != kora.MAGIC or version != 2 or base != kora.align(64+n) or path.stat().st_size != size
            or size != reference["bytes"] or header["mode"] != reference["mode"]
            or header["source"] != reference["source"] or actual != digest
            or digest.hex() != reference["payload_sha256"]):
        raise ValueError(f"{path.name} differs from the verified original")
    return reference


def images(a, baseline, source, held):
    """Reuse exact images, or regenerate a missing family from its original inputs."""
    a.require(kora.file_sha(source) == baseline["pilot"]["checkpoint_sha256"], "Pilot weights changed")
    a.require(held.digest == baseline["pilot"]["validation_sha256"], "Validation generation changed")
    tokenizer = a.ARTIFACTS / "tokenizer.json"
    if not tokenizer.exists():
        shutil.copyfile(held.paths["tokenizer.json"], tokenizer)
    a.require(kora.file_sha(tokenizer) == kora.file_sha(held.paths["tokenizer.json"]), "Tokenizer changed")
    for family in FAMILIES:
        modes = ("FP32", *a.MODES) if family == "pilot" else a.MODES
        missing = [mode for mode in modes if not a.image_path(family, mode).exists()]
        if missing:
            if family == "synthetic":
                meta, state = kora.synthetic(baseline["synthetic"]["seed"])
            else:
                meta, state = kora.load_checkpoint(source)
                meta["tokenizer_sha256"] = kora.file_sha(tokenizer)
            for mode in missing:
                a.convert(family, meta, state, mode)
            del state
            gc.collect()
        for mode in modes:
            export_record(a.image_path(family, mode), baseline[family]["results"][mode]["export"])
    return tokenizer


def check_synthetic(a, rust, baseline):
    from config_510m import Config510M
    from model_510m import Kora510M
    model = Kora510M(Config510M()).eval()
    result = dict(seed=baseline["synthetic"]["seed"], counts=baseline["synthetic"]["counts"], results={})
    a.require(model.census()["stored"] == result["counts"]["stored"], "Production census mismatch")
    for mode in a.MODES:
        path = a.image_path("synthetic", mode)
        a.load_oracle(model, path)
        row = a.production_parity(model, rust, path)
        result["results"][mode] = dict(export=baseline["synthetic"]["results"][mode]["export"], same_weights=row)
        print(f"Production {mode} logit max {row['max_logit_diff']:.3g}", flush=True)
    return result


def launch_timing(a, rust, cpu, family, mode, batch, held, *, fixed=False):
    """Take a complete triplet. CPU load never selects an individual speed sample."""
    prompt, targets = a.benchmark_inputs(held, family)
    image = a.image_path(family, mode)
    options = ["--ids", rust.ids("prompt", prompt), "--warmup", "16", "--runs", 3, "--batch", batch]
    options.extend(["--continuation", rust.ids("continuation", targets)] if fixed else ["--tokens", 128])
    window = cpu.select(rust.threads, 180) if cpu else None
    if cpu:
        cpu.restrict(sum(1 << i for i in window["logical_processors"]))
    try:
        data = rust.cli("bench", image, *options)
    finally:
        if cpu:
            cpu.restrict(cpu.original)
    data["preflight"] = window
    samples = data["samples"]
    a.require(data["batch"] == batch and data["runs"] == len(samples) == 3, "Incomplete benchmark")
    a.require(all(r["expert_rows"] == 128*batch*(16 if family == "pilot" else 24) for r in samples),
              "Incorrect sparse execution count")
    for name in ("prefill_tps", "decode_tps"):
        a.require(data[name] == statistics.median(s[name] for s in samples), "Wrong throughput median")
    signatures = {tuple(s.get("lane_traces", [s["trace"]])) for s in samples}
    a.require(len(signatures) == 1 and len(next(iter(signatures))) == batch, "Nondeterministic batch")
    for key in ("prefill_ms_per_token", "decode_ms_per_token"):
        data["median_"+key] = {sub: statistics.median(s[key][sub] for s in samples)
                               for sub in samples[0][key]}
    return data


def verify_lanes(a, counted, family, mode, batch):
    """Compare every distribution for independent BOS patterns to the B1 implementation."""
    path = a.image_path(family, mode)
    extra = ["--verify-batch"] if batch > 1 else []
    run = counted.cli("bench", path, "--batch", batch, "--prompt", 16, "--tokens", 16,
                      "--runs", 1, "--warmup", 4, *extra)
    sample = run["samples"][0]
    a.require(sample["decode_allocations"] == 0, "Decode allocated")
    if batch > 1:
        a.require(run["verification"]["bit_exact"] and run["verification"]["lanes"] == batch,
                  "Batched decode differs from independent sessions")
    return dict(decode_allocations=0, expert_rows=sample["expert_rows"], verification=run.get("verification"))


def benchmarks(a, rust, counted, held, report):
    if os.name == "nt":
        from bench_idle_windows import Processors
        cpu = Processors()
    else:
        cpu = None
    bench = report.setdefault("benchmarks", dict(
        batches=BATCHES, threads=rust.threads, warmup=16, prompt=64, tokens_per_lane=128, runs=3,
        selection="First complete B1 triplet with every decode background CPU load <= 25%. "
                  "Batched runs use the first triplet after a low-load preflight.",
        results={}, other_attempts={}))
    a.require(bench["threads"] == rust.threads, "Thread count changed between runs")
    for batch in BATCHES:
        for family in FAMILIES:
            for mode in a.MODES:
                row = bench["results"].setdefault(family, {}).setdefault(mode, {})
                lane = row.setdefault(str(batch), {})
                if "check" not in lane:
                    lane["check"] = verify_lanes(a, counted, family, mode, batch)
                    a.record(report)
                for workload in (("greedy", "fixed") if batch == 1 else ("greedy",)):
                    if workload in lane:
                        continue
                    key = f"{family}/{mode}/B{batch}/{workload}"
                    deadline = time.monotonic()+300.
                    while True:
                        data = launch_timing(a, rust, cpu, family, mode, batch, held, fixed=workload == "fixed")
                        if batch != 1 or not cpu or all(r["background_cpu_percent"] <= 25. for r in data["samples"]):
                            break
                        bench["other_attempts"].setdefault(key, []).append(data)
                        a.record(report)
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"Cannot qualify {key} under load. Saved all completed results.")
                    if batch > 1:
                        a.require(data["samples"][0]["trace"] == row["1"]["greedy"]["samples"][0]["trace"],
                                  f"{key} lane zero disagrees with B1")
                    lane[workload] = data
                    print(f"{key} prefill {data['prefill_tps']:.1f} decode {data['decode_tps']:.1f} "
                          f"peak {data['peak_rss_mib']:.2f} MiB", flush=True)
                    a.record(report)


def cleanup(a, report):
    """Remove only the five verified, regenerable images after saving every result."""
    a.require(report["stage"] == "complete" and report["code_sha256"] == a.code_digests(),
              "Cleanup requires a complete audit for this version")
    a.require(a.AUDIT.is_file() and json.loads(a.AUDIT.read_bytes())["stage"] == "complete",
              "Audit was not committed to disk")
    folder = a.ARTIFACTS.resolve()
    a.require(folder.parent == a.ROOT and not a.ARTIFACTS.is_symlink(), "Unexpected artifact directory")
    for family in FAMILIES:
        for mode in a.MODES:
            row = report["benchmarks"]["results"][family][mode]
            a.require(all(row[str(n)]["greedy"]["runs"] == 3 for n in BATCHES), "Incomplete rate table")
    cleanup_report = report.setdefault("cleanup", dict(removed={}, synthetic_bytes_freed=0, total_bytes_freed=0))
    targets = [("synthetic", m) for m in a.MODES] + [("pilot", "FP32"), ("pilot", "BF16")]
    paths = []
    for family, mode in targets:
        p = a.image_path(family, mode)
        if p.name in cleanup_report["removed"] and not p.exists():
            continue
        a.require(not p.is_symlink() and p.resolve().parent == folder and p.is_file(),
                  f"Unexpected image path {p.name}")
        info = report[family]["results"][mode]["export"]
        export_record(p, info)
        paths.append((family, p, info["bytes"]))
    for family, p, size in paths:
        p.unlink()
        cleanup_report["removed"][p.name] = size
        cleanup_report["total_bytes_freed"] += size
        if family == "synthetic":
            cleanup_report["synthetic_bytes_freed"] += size
        a.record(report)
    cleanup_report["retained"] = {p.relative_to(folder).as_posix(): p.stat().st_size
                                  for p in folder.rglob("*") if p.is_file()}
    cleanup_report["retained_bytes"] = sum(cleanup_report["retained"].values())
    for mode in ("Q8_0", "Q4_0"):
        export_record(a.image_path("pilot", mode), report["pilot"]["results"][mode]["export"])
    a.require(cleanup_report["retained_bytes"] < 200_000_000, "Artifact budget exceeded")
    a.record(report)


def execute(a, args, root, held):
    first = a.ROOT / "audit_kora_rs_v27.json"
    baseline = json.loads(first.read_bytes())
    a.AUDIT = a.ROOT / "audit_kora_rs_v27_phase2.json"
    if args.cleanup_phase2:
        cleanup(a, json.loads(a.AUDIT.read_bytes()))
        return
    sys.path.insert(0, str(root / "kora_510m_posttrain"))
    source = args.checkpoint or a.checkpoint(root)
    previous = json.loads(a.AUDIT.read_bytes()) if a.AUDIT.exists() else {}
    if args.resume_phase2:
        report = previous
        a.require(report.get("code_sha256") == a.code_digests(), "Build or audit source changed, run from scratch")
        if report["stage"] == "complete":
            if not args.keep_large and "cleanup" not in report:
                cleanup(a, report)
            return
    else:
        report = dict(stage="starting", code_sha256=a.code_digests(), phase1=dict(
            report=first.name, sha256=a.kora.file_sha(first), build=baseline["build"],
            b1=baseline["screened_benchmarks"]["results"]),
            environment=dict(cpu=a.cpu_name(), logical_cpus=os.cpu_count(), os=platform.system(),
                             python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                             torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
                             torch_cuda=torch.version.cuda, torch_hip=torch.version.hip, device="cpu",
                             gpu_work_submitted=False, omp_num_threads=os.environ["OMP_NUM_THREADS"]))
    serial = a.WORK / "phase1_serial.json"
    serial_report = json.loads(serial.read_bytes()) if serial.exists() else previous.get("phase1", {}).get("serial")
    if serial_report and serial_report["complete"]:
        a.require(serial_report["binary_sha256"] == baseline["build"]["sha256"]
                  and serial_report["validation_sha256"] == held.digest and serial_report["threads"] == args.threads,
                  "Incompatible Phase 1 serial data")
        report["phase1"]["serial"] = serial_report
    with tempfile.TemporaryDirectory(dir=a.WORK, prefix="phase2-") as workdir:
        tmp = Path(workdir)
        binary, counted, checked = a.build(tmp)
        if args.resume_phase2:
            a.require(report["build"]["sha256"] == checked["sha256"], "Release executable changed")
        report["build"] = checked
        rust = a.Rust(binary, tmp, args.threads)
        probe = a.Rust(counted, tmp, args.threads)
        tokenizer = images(a, baseline, source, held)
        if "interop" not in report:
            report["stage"] = "posttraining"
            a.record(report)
            report["interop"] = interop(a, rust, probe)
            print("Stage 2 export, resume, logits, greedy verification and SSE passed", flush=True)
            a.record(report)
        if "http" not in report:
            report["tokenizer"] = tokenizer_check(rust, a.image_path("pilot", "Q8_0"), tokenizer)
            report["http"] = {m: http_check(rust, a.image_path("pilot", m), tokenizer) for m in ("Q8_0", "Q4_0")}
            print("Native tokenizer and real HTTP/SSE passed", flush=True)
            a.record(report)
        if "mini" not in report:
            report["mini"] = a.mini_audit(rust)
            a.record(report)
        if not report.get("pilot_complete"):
            report["stage"] = "pilot"
            a.pilot_audit(rust, root, source, held, report, reuse=baseline["pilot"]["results"])
            report["pilot_complete"] = True
            a.record(report)
            gc.collect()
        if "synthetic" not in report:
            report["stage"] = "production"
            report["synthetic"] = check_synthetic(a, rust, baseline)
            a.record(report)
            gc.collect()
        if "full_context" not in report:
            report["stage"] = "context"
            a.record(report)
            report["full_context"] = a.context_audit(rust, held)
            a.record(report)
        report["stage"] = "throughput"
        a.record(report)
        if args.checks_only:
            return
        benchmarks(a, rust, probe, held, report)
        a.require(a.code_digests() == report["code_sha256"], "Sources changed while measuring")
        report["stage"] = "complete"
        a.record(report)
    if not args.keep_large:
        cleanup(a, report)
    print(f"Finished {a.AUDIT.name}", flush=True)
