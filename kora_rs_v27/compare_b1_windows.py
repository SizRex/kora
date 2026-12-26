"""Alternate two verified executables on exactly the same CPU mask and prompts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import tempfile
import time

import check_kora_rs_v27 as audit
from bench_idle_windows import Processors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=audit.ROOT / "target" / "phase1" / audit.EXE)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--timeout", type=float, default=240.)
    args = parser.parse_args()
    audit.AUDIT = audit.ROOT / "audit_kora_rs_v27_phase2.json"
    report = json.loads(audit.AUDIT.read_bytes())
    audit.require(report["stage"] == "complete", "Complete the main Phase 2 audit first")
    cpu = Processors()
    threads = report["benchmarks"]["threads"]
    held = audit.HeldOut(args.validation or audit.validation(audit.ROOT.parent))
    audit.require(held.digest == report["pilot"]["validation_sha256"], "Unexpected validation data")
    binaries = {"before": args.before.resolve(), "after": audit.ROOT / report["build"]["file"]}
    for name, sha in [("before", report["phase1"]["build"]["sha256"]), ("after", report["build"]["sha256"])]:
        audit.require(audit.kora.file_sha(binaries[name]) == sha, f"Unexpected {name} executable")
    section = report.setdefault("paired_b1", dict(threads=threads, runs=3, tokens=128, prompt=64, warmup=16,
        methods="Alternate executable order within a pair. Same input and CPU mask for both builds. "
                "Keep the first three pairs where both background CPU percentages are at most 25%.",
        script_sha256=audit.kora.file_sha(__file__), complete=False, results={}))
    audit.require(section["script_sha256"] == audit.kora.file_sha(__file__), "Paired methodology changed")
    if section["complete"]:
        return
    with tempfile.TemporaryDirectory(dir=audit.WORK) as work:
        runners = {name: audit.Rust(binary, Path(work), threads) for name, binary in binaries.items()}
        for family in ("pilot", "synthetic"):
            prompt, _ = audit.benchmark_inputs(held, family)
            items = section["results"].setdefault(family, {})
            for mode in audit.MODES:
                image = audit.image_path(family, mode)
                data = items.setdefault(mode, dict(pairs=[], other_attempts=[]))
                if "before_tps" in data:
                    continue
                _, _, sha = audit.read_image(image)
                audit.require(sha == report[family]["results"][mode]["export"]["payload_sha256"],
                              "Different model from main audit")
                deadline = time.monotonic()+args.timeout
                while len(data["pairs"]) < 3:
                    left = deadline-time.monotonic()
                    if left <= 0:
                        raise TimeoutError("Paired CPU load window expired. All pairs so far are retained.")
                    load = cpu.select(threads, left)
                    if load["machine_mean_pct"] > 25.:
                        continue
                    order = ["before", "after"] if len(data["pairs"]) % 2 == 0 else ["after", "before"]
                    pair = dict(preflight=load, order=order)
                    cpu.restrict(sum(1 << i for i in load["logical_processors"]))
                    try:
                        for name in order:
                            rust = runners[name]
                            run = rust.cli("bench", image, "--ids", rust.ids("ids", prompt),
                                           "--tokens", 128, "--warmup", 16, "--runs", 1)
                            pair[name] = run["samples"][0]
                    finally:
                        cpu.restrict(cpu.original)
                    for name in order:
                        audit.require(pair[name]["final_position"] == 192, "Unexpected BOS in paired test")
                    key = "pairs" if max(pair[n]["background_cpu_percent"] for n in order) <= 25 else "other_attempts"
                    data[key].append(pair)
                    audit.record(report)
                for name in ("before", "after"):
                    data[name+"_tps"] = statistics.median(x[name]["decode_tps"] for x in data["pairs"])
                data["speedup"] = data["after_tps"]/data["before_tps"]
                data["same_traces"] = all(x["before"]["trace"] == x["after"]["trace"] for x in data["pairs"])
                print(f"{family} {mode} {data['before_tps']:.1f} -> {data['after_tps']:.1f} "
                      f"({data['speedup']:.2f}x)", flush=True)
                audit.record(report)
    section["complete"] = True
    audit.record(report)


if __name__ == "__main__":
    main()
