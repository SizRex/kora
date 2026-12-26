"""Verify the background CPU load of each Windows benchmark triplet.

Reuse every qualifying result and remeasure only whole triplets interrupted by
other work. All attempts are kept. Throughput never enters the selection rule.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import check_kora_rs_v27 as audit
from bench_idle_windows import Processors


def qualifies(data, ceiling):
    samples = data["samples"]
    return len(samples) == 3 and all(
        s["background_cpu_percent"] is not None and s["background_cpu_percent"] <= ceiling
        for s in samples
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--ceiling", type=float, default=25., help="Maximum other CPU use in each run, percent")
    parser.add_argument("--timeout", type=float, default=180., help="Seconds per pending workload")
    args = parser.parse_args()
    audit.require(0 < args.ceiling <= 100 and args.timeout > 0, "Invalid load or time limit")
    report = json.loads(audit.AUDIT.read_bytes())
    original = report.get("idle_benchmarks")
    binary = audit.ROOT / "target" / "release" / audit.EXE
    audit.require(original and report["stage"] == "complete", "Run the main audit and bench_idle_windows.py")
    audit.require(report["code_sha256"] == audit.code_digests()
                  and original["script_sha256"] == audit.kora.file_sha(audit.ROOT / "bench_idle_windows.py")
                  and report["build"]["sha256"] == audit.kora.file_sha(binary),
                  "The audited build has changed")
    held = audit.HeldOut(args.validation or audit.validation(audit.ROOT.parent))
    audit.require(held.digest == report["pilot"]["validation_sha256"], "Validation generation changed")
    cpu = Processors()
    audit.require(cpu.cores == original["physical_core_groups"], "CPU topology changed")
    threads = original["threads"]
    section = report.setdefault("screened_benchmarks", dict(
        ceiling_pct=args.ceiling, threads=threads, runs=3,
        script_sha256=audit.kora.file_sha(__file__),
        selection="First whole triplet with every measured background CPU percentage at or below ceiling",
        attempts={}, results={}, complete=False))
    audit.require(section["ceiling_pct"] == args.ceiling and section["script_sha256"] == audit.kora.file_sha(__file__),
                  "Screening settings have changed. Start with a fresh main audit.")
    if section["complete"]:
        print("The low-load benchmark is already complete.")
        return
    with tempfile.TemporaryDirectory(dir=audit.WORK) as work:
        rust = audit.Rust(binary, Path(work), threads)
        for family, modes in original["results"].items():
            prompt, continuation = audit.benchmark_inputs(held, family)
            for mode, items in modes.items():
                image = audit.image_path(family, mode)
                _, _, sha = audit.read_image(image)
                audit.require(sha == report[family]["results"][mode]["export"]["payload_sha256"],
                              "Image changed after verification")
                results = section["results"].setdefault(family, {}).setdefault(mode, {})
                for name, first in items.items():
                    if name in results:
                        continue
                    key = f"{family}/{mode}/{name}"
                    attempts = section["attempts"].setdefault(key, [])
                    data = attempts[-1] if attempts else first
                    deadline = time.monotonic()+args.timeout
                    while not qualifies(data, args.ceiling):
                        remaining = deadline-time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError(f"Still waiting for lower CPU load on {key}. Partial results saved.")
                        window = cpu.select(threads, remaining)
                        if window["machine_mean_pct"] > args.ceiling:
                            continue
                        mask = sum(1 << i for i in window["logical_processors"])
                        cpu.restrict(mask)
                        try:
                            data = audit.benchmark(rust, image, prompt, continuation, fixed=name == "fixed")
                        finally:
                            cpu.restrict(cpu.original)
                        audit.require(data["samples"][0]["trace"] == first["samples"][0]["trace"],
                                      "Output trace changed during verification")
                        data["preflight"] = window
                        attempts.append(data)
                        audit.record(report)
                    results[name] = data
                    print(f"{key} load {max(s['background_cpu_percent'] for s in data['samples']):.1f}% "
                          f"decode {data['decode_tps']:.1f} tok/s, additional triplets {len(attempts)}", flush=True)
                    audit.record(report)
    section["complete"] = True
    audit.record(report)


if __name__ == "__main__":
    main()
