"""Replay the same B8/B16/B32 prompts serially with the archived B1 executable.

The original executable has no batched mode. Sum its timed decode intervals
over independent lanes and exclude process startup and weight loading.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile

import check_kora_rs_v27 as audit


def lane_prompt(prompt, lane, vocab, bos):
    return [v if lane == 0 or v == bos else 8+(v+lane*7919) % (vocab-8) for v in prompt]


def aggregate(lanes):
    result = {}
    for batch in (8, 16, 32):
        samples = []
        for i in range(3):
            times = [entry["samples"][i] for entry in lanes[:batch]]
            decode = sum(sample["decode_seconds"] for sample in times)
            prefill = sum(sample["prefill_seconds"] for sample in times)
            loads = [s["background_cpu_percent"] for s in times if s["background_cpu_percent"] is not None]
            samples.append(dict(decode_seconds=decode, decode_tps=128*batch/decode,
                                prefill_seconds=prefill, prefill_tps=64*batch/prefill,
                                median_background_pct=statistics.median(loads) if loads else None))
        result[str(batch)] = dict(decode_tps=statistics.median(s["decode_tps"] for s in samples),
                                  prefill_tps=statistics.median(s["prefill_tps"] for s in samples), samples=samples)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    base = json.loads((audit.ROOT / "audit_kora_rs_v27.json").read_bytes())
    binary_sha = audit.kora.file_sha(args.binary)
    audit.require(binary_sha == base["build"]["sha256"], "Expected the original Phase 1 executable")
    held = audit.HeldOut(args.validation or audit.validation(audit.ROOT.parent))
    audit.require(held.digest == base["pilot"]["validation_sha256"], "Unexpected validation generation")
    path = audit.WORK / "phase1_serial.json"
    threads = base["benchmarks"]["threads"]
    progress = json.loads(path.read_bytes()) if path.exists() else dict(
        binary_sha256=binary_sha, validation_sha256=held.digest, threads=threads, runs=3,
        script_sha256=audit.kora.file_sha(__file__),
        method="Original executable, one lane per process, aggregate timed intervals only",
        prompt_tokens=64, decode_tokens=128, warmup=16, results={}, complete=False)
    audit.require(progress["binary_sha256"] == binary_sha and progress["script_sha256"] == audit.kora.file_sha(__file__),
                  "The reference workload changed")
    if os.name == "nt":
        from bench_idle_windows import Processors
        cpu = Processors()
    else:
        cpu = None

    def save():
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(progress, allow_nan=False, indent=2)+"\n", encoding="utf-8")
        os.replace(partial, path)

    with tempfile.TemporaryDirectory(dir=audit.WORK) as work:
        rust = audit.Rust(args.binary.resolve(), Path(work), threads)
        for family in ("pilot", "synthetic"):
            items = progress["results"].setdefault(family, {})
            prompt, _ = audit.benchmark_inputs(held, family)
            for mode in audit.MODES:
                image = audit.image_path(family, mode)
                header, _, sha = audit.read_image(image)
                audit.require(sha == base[family]["results"][mode]["export"]["payload_sha256"],
                              "Different image from the Phase 1 reference")
                config = header["topology"]
                entry = items.setdefault(mode, dict(image_sha256=sha, lanes=[], windows=[]))
                if "groups" in entry:
                    continue
                while len(entry["lanes"]) < 32:
                    start = len(entry["lanes"])
                    window = cpu.select(threads, 180) if cpu else None
                    if cpu:
                        cpu.restrict(sum(1 << i for i in window["logical_processors"]))
                    entry["windows"].append(dict(first_lane=start, preflight=window))
                    try:
                        for lane in range(start, min(start+8, 32)):
                            ids = lane_prompt(prompt, lane, config["vocab_size"], config["bos_id"])
                            data = rust.cli("bench", image, "--ids", rust.ids("ids", ids),
                                            "--tokens", 128, "--warmup", 16, "--runs", 3)
                            samples = [{key: row[key] for key in ("prefill_seconds", "decode_seconds",
                                        "background_cpu_percent", "trace", "final_position")} for row in data["samples"]]
                            audit.require(len(samples) == 3 and len({s["trace"] for s in samples}) == 1,
                                          "Nondeterministic reference")
                            entry["lanes"].append(dict(lane=lane, samples=samples))
                            save()
                    finally:
                        if cpu:
                            cpu.restrict(cpu.original)
                    print(f"Phase 1 {family} {mode} completed {len(entry['lanes'])}/32 lanes", flush=True)
                entry["groups"] = aggregate(entry["lanes"])
                save()
    progress["complete"] = True
    save()


if __name__ == "__main__":
    main()
