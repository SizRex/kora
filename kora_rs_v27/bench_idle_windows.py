"""Repeat a completed CPU audit on low-load logical processors on Windows.

Only this process and its own benchmark children inherit the temporary mask.
Selection is based solely on a preflight sample, never on measured throughput.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

import check_kora_rs_v27 as audit


class Core(ct.Structure):
    _fields_ = [("mask", ct.c_size_t), ("kind", ct.c_uint32), ("data", ct.c_ulonglong*2)]


class Times(ct.Structure):
    _fields_ = [("idle", ct.c_longlong), ("kernel", ct.c_longlong), ("user", ct.c_longlong),
                ("dpc", ct.c_longlong), ("interrupt", ct.c_longlong), ("count", ct.c_uint32)]


class Processors:
    def __init__(self):
        if os.name != "nt" or ct.sizeof(ct.c_size_t) != 8 or not 1 <= (os.cpu_count() or 0) <= 64:
            raise OSError("This optional benchmark requires a single Windows x64 processor group")
        self.n = os.cpu_count()
        k = self.kernel = ct.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = ct.c_void_p
        k.GetProcessAffinityMask.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
        k.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        self.handle = k.GetCurrentProcess()
        current, system = ct.c_size_t(), ct.c_size_t()
        if not k.GetProcessAffinityMask(self.handle, ct.byref(current), ct.byref(system)):
            raise ct.WinError(ct.get_last_error())
        self.original = current.value
        size = ct.c_uint32()
        k.GetLogicalProcessorInformation(None, ct.byref(size))
        data = (Core*(size.value//ct.sizeof(Core)))()
        if not k.GetLogicalProcessorInformation(data, ct.byref(size)):
            raise ct.WinError(ct.get_last_error())
        self.cores = [[i for i in range(self.n) if item.mask & self.original & (1 << i)]
                      for item in data if item.kind == 0 and item.mask & self.original]
        self.query = ct.WinDLL("ntdll").NtQuerySystemInformation
        self.query.argtypes = [ct.c_uint32, ct.c_void_p, ct.c_uint32, ct.POINTER(ct.c_uint32)]
        self.query.restype = ct.c_long

    def restrict(self, mask):
        if not self.kernel.SetProcessAffinityMask(self.handle, mask):
            raise ct.WinError(ct.get_last_error())

    def snapshot(self):
        rows = (Times*self.n)()
        size = ct.c_uint32()
        # SystemProcessorPerformanceInformation returns cumulative CPU times.
        if self.query(8, rows, ct.sizeof(rows), ct.byref(size)) or size.value != ct.sizeof(rows):
            raise OSError("Cannot sample per-processor CPU time")
        return [(v.kernel+v.user, v.idle) for v in rows]

    def select(self, threads, timeout):
        audit.require(len(self.cores) >= threads, "Need one available physical core per thread")
        start = time.monotonic()
        while True:
            first = self.snapshot()
            time.sleep(0.75)
            second = self.snapshot()
            load = [max(0., 100.*(1.-(b[1]-a[1])/max(1, b[0]-a[0])))
                    for a, b in zip(first, second, strict=True)]
            # Prefer lightly loaded cores as well as lightly loaded SMT lanes.
            ranked = []
            for group in self.cores:
                lane = min(group, key=load.__getitem__)
                sibling = sum(load[j] for j in group if j != lane)
                ranked.append((load[lane]+0.25*sibling, lane))
            chosen = sorted(j for _, j in sorted(ranked)[:threads])
            avg = statistics.mean(load[i] for i in chosen)
            peak = max(load[i] for i in chosen)
            if avg <= 10. and peak <= 25.:
                return dict(logical_processors=chosen, selected_mean_pct=avg, selected_max_pct=peak,
                            machine_mean_pct=statistics.mean(load), sample_seconds=0.75,
                            elapsed_seconds=time.monotonic()-start)
            if time.monotonic()-start > timeout:
                raise TimeoutError("No low-load window. The previous report remains intact.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--timeout", type=float, default=120., help="Maximum preflight seconds per workload")
    args = parser.parse_args()
    report = json.loads(audit.AUDIT.read_text(encoding="utf-8"))
    binary = audit.ROOT / "target" / "release" / audit.EXE
    audit.require(report["stage"] == "complete" and report["code_sha256"] == audit.code_digests()
                  and report["build"]["sha256"] == audit.kora.file_sha(binary),
                  "Run the main audit first")
    held = audit.HeldOut(args.validation or audit.validation(audit.ROOT.parent))
    audit.require(held.digest == report["pilot"]["validation_sha256"], "Validation generation changed")
    cpus = Processors()
    threads = report["benchmarks"]["threads"]
    section = dict(threads=threads, physical_core_groups=cpus.cores, runs=3,
                   selection="one lane per core, selected mean <= 10%, max <= 25% before launch",
                   script_sha256=audit.kora.file_sha(__file__), results={})
    with tempfile.TemporaryDirectory(dir=audit.WORK) as work:
        rust = audit.Rust(binary, Path(work), threads)
        for family in ("pilot", "synthetic"):
            items = section["results"][family] = {}
            prompt, continuation = audit.benchmark_inputs(held, family)
            for mode in audit.MODES:
                image = audit.image_path(family, mode)
                _, _, sha = audit.read_image(image)
                audit.require(sha == report[family]["results"][mode]["export"]["payload_sha256"],
                              "Image changed after verification")
                item = items[mode] = {}
                for name in ("greedy", "fixed"):
                    window = cpus.select(threads, args.timeout)
                    mask = sum(1 << i for i in window["logical_processors"])
                    cpus.restrict(mask)
                    try:
                        data = audit.benchmark(rust, image, prompt, continuation, fixed=name == "fixed")
                    finally:
                        cpus.restrict(cpus.original)
                    previous = report["benchmarks"]["results"][family][mode][name]
                    audit.require(data["samples"][0]["trace"] == previous["samples"][0]["trace"],
                                  "Changing affinity changed the output trace")
                    item[name] = dict(data, preflight=window)
                    print(f"{family:10} {mode:5} {name:6} selected load {window['selected_mean_pct']:5.1f}% "
                          f"prefill {data['prefill_tps']:8.2f} decode {data['decode_tps']:8.2f}", flush=True)
    report["idle_benchmarks"] = section
    audit.record(report)


if __name__ == "__main__":
    main()
