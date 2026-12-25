"""Local hardware qualification for the optional native GPU backend."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import time

import check_vulkan as audit

ROOT = audit.ROOT
TARGET = ROOT / "target"
WORK = (("b1", 1, 64, False), ("spec", 1, 64, True), ("b32", 32, 384, False))
LOCK = "820362b0b099406a3617909775da1be2d60f7c17fe36784311168e6b9fa2c669"


def lock_digest():
    """Compare the Git representation even in a Windows autocrlf checkout."""
    return hashlib.sha256((ROOT / "Cargo.lock").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=True) + "\n", encoding="utf-8")


class ComputeCounter(audit.WindowsCounter):
    """Desktop video encode/decode is a separate fixed-function engine."""
    def read(self):
        return {k: v for k, v in super().read().items() if "_engtype_Video" not in k}


def measured(argv):
    clock = ComputeCounter(r"\GPU Engine(*)\Running Time")
    try:
        until = time.perf_counter() + 300
        retries = []
        while time.perf_counter() < until:
            a = clock.read()
            start = time.perf_counter()
            time.sleep(0.55)
            b = clock.read()
            if not a or not b or audit.activity(a, b, time.perf_counter() - start)[0] > 10:
                continue
            data, peak, load = audit.timed_run(argv, clock)
            if load[0] <= 10:
                return data, peak, load, retries
            retries.append(load[0])
            print(f"External load {load[0]:.1f}%, repeating", flush=True)
        raise TimeoutError("no quiet compute window")
    finally:
        clock.close()


def time_case(exe, model, case, profile=None, repeats=3, prompt=None):
    key, batch, tokens, spec = case
    argv = [exe, "bench", "--device", "vulkan", "--model", model, "--batch", str(batch),
            "--max-tokens", str(tokens), "--repeat", str(repeats)]
    if prompt is not None:
        argv.extend(["--prompt", prompt])
    if spec:
        argv.append("--spec")
    if profile:
        os.environ["KORA_GPU_PROFILE"] = profile
    else:
        os.environ.pop("KORA_GPU_PROFILE", None)
    data, peak, load, retries = measured(argv)
    audit.check(data["gpu"]["backend"] == "Vulkan" and "7900 XTX" in data["gpu"]["adapter"], "wrong adapter")
    if spec:
        audit.check(data["bit_exact"] is True, "spec drift")
    if profile:
        p = data["gpu"]["profile"]
        d = p["decode"]
        n = d["passes"]
        p["decode_us_per_pass"] = {k: val / n for k, val in d.items() if k.endswith("_us")}
        p["per_pass_stages_us"] = {k: v["gpu_us"] / n for k, v in d["stages"].items()}
        print(model.stem, key, profile, round(d["gpu_us"]/n, 2), "us",
              [(k, round(t, 2)) for k, t in sorted(p["per_pass_stages_us"].items(), key=lambda x:-x[1])[:8]], flush=True)
        return p
    if repeats == 3:
        stats = audit.rates(data, "spec" if spec else "greedy", batch, tokens, peak, load)
        stats["retries_external_percent"] = retries
    else:
        stats = data["spec" if spec else "greedy"]
        stats["median_tok_s"] = statistics.median(r["tok_s"] for r in stats["runs"])
    print(model.stem, key, exe.name, round(stats["median_tok_s"], 1), "tok/s", round(peak, 1), "MiB", flush=True)
    return stats


def qualify(exe, models, out):
    original = json.loads((ROOT / "audit_vulkan.json").read_bytes())
    result = {"executable": audit.digest(exe), "fixtures": {}, "parity": {}, "batches": {},
              "dx12": {}, "shared": {}, "portable": {}, "http": {}}
    def check_scores(data):
        diff = max(data[k] for k in ("lm_max_abs_diff", "max_abs_diff", "mtp_max_abs_diff"))
        audit.check(diff < 5.e-6, f"score drift {diff}")
        audit.check(len(data["sampling"]["ids"]) == 32, "short seeded decode")
        audit.check(data["semantic_slots_exact"] and data["bayes_decode_checked"], "missing verification")
        return diff
    clean = {k:v for k,v in os.environ.items() if not k.startswith("KORA_GPU_")}
    for size in ["small", "full"]:
        for fmt in audit.MODES:
            key = size + "/" + fmt
            model = models / size / (fmt + ".bin")
            result["fixtures"][key] = audit.digest(model)
            audit.check(result["fixtures"][key] == original["fixtures"][key]["sha256"], "fixture changed")
            row = result["parity"][key] = {}
            for tile in (64, 1, 2, 32):
                data = audit.verify(exe, model, env=dict(clean, KORA_GPU_VERIFY_TILE=str(tile)))
                diff = check_scores(data)
                audit.check(data["gpu"]["tuned"] and data["gpu"]["subgroup_reduction"], "unexpected fallback")
                if tile == 64:
                    row["default"] = data
                else:
                    audit.check(data["decode_ids"] == row["default"]["decode_ids"], "decode changed")
                    row[str(tile)] = {k:data[k] for k in ("compared_rows", "scores_per_head", "lm_max_abs_diff",
                        "max_abs_diff", "mtp_max_abs_diff", "semantic_slots_exact", "argmax_exact",
                        "lambda_max_abs_diff", "lift_max_abs_diff")}
                print(key, "tile", tile, "max error", diff, flush=True)
                write(out, result)
            result["batches"][key] = [audit.batched_parity(exe, model, 16, True),
                                      audit.batched_parity(exe, model, 32, False)]
            print(key, "ragged B16/B32 passed", flush=True)
            data = audit.verify(exe, model, backend="dx12", env=dict(clean, WGPU_BACKEND="dx12"))
            check_scores(data)
            result["dx12"][key] = data
            for option, name in (("KORA_GPU_SHARED", "shared"), ("KORA_GPU_PORTABLE", "portable")):
                data = audit.verify(exe, model, env=dict(clean, **{option:"1"}))
                audit.check(not data["gpu"]["tuned"], "fallback not selected")
                if name == "shared":
                    audit.check(not data["gpu"]["subgroup_reduction"], "shared reduction not selected")
                check_scores(data)
                result[name][key] = data
            if size == "full":
                result["http"][fmt] = audit.serve(exe, model)
            write(out, result)
    result["cli"] = audit.cli_checks(exe, models / "small" / "q4_0.bin")
    result["context"] = audit.full_context(exe, models / "full" / "q4_0.bin")
    result["pass"] = True
    write(out, result)
    print("Device qualification passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=TARGET/"step10")
    parser.add_argument("--exe", type=Path, default=ROOT/"bin/windows-x86_64/kora-rs-vulkan.exe")
    parser.add_argument("--before", type=Path)
    parser.add_argument("--formats", nargs="+", default=audit.MODES)
    parser.add_argument("--cases", nargs="+", default=[c[0] for c in WORK])
    parser.add_argument("--profile", nargs="+", choices=["dispatch", "pass"])
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    TARGET.mkdir(exist_ok=True)
    prior = json.loads((ROOT/"audit_vulkan.json").read_bytes())
    audit.check(lock_digest() == LOCK, "lockfile changed")
    if args.qualify:
        qualify(args.exe.resolve(strict=True), args.models.resolve(strict=True), args.out)
        return
    executables = {"after": args.exe.resolve(strict=True)}
    if args.before:
        executables["before"] = args.before.resolve(strict=True)
        audit.check(audit.digest(args.before) == prior["executable"]["sha256"], "unexpected baseline")
    results = {"platform": platform.platform(), "executables": {k:audit.digest(v) for k,v in executables.items()},
               "measurements": {}}
    for mi, mode in enumerate(args.formats):
        model = (args.models/"full"/(mode+".bin")).resolve(strict=True)
        audit.check(audit.digest(model) == prior["fixtures"][f"full/{mode}"]["sha256"], "wrong fixture")
        rows = results["measurements"][mode] = {}
        for ci, case in enumerate(WORK):
            if case[0] not in args.cases:
                continue
            row = rows[case[0]] = {}
            if args.profile:
                for kind in args.profile:
                    row[kind] = time_case(args.exe, model, case, kind, 1)
            else:
                pairs = list(executables.items())
                if (mi + ci) % 2 == 0:
                    pairs.reverse()
                for key, path in pairs:
                    row[key] = time_case(path, model, case, repeats=args.repeat)
                if args.before:
                    row["speedup"] = row["after"]["median_tok_s"] / row["before"]["median_tok_s"]
            write(args.out, results)


if __name__ == "__main__":
    main()
