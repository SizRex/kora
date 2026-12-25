"""Historical clean Windows Vulkan A/B benchmark and independent CPU fixture builder."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import check_rdna3 as rd
import check_vulkan as audit

ROOT = audit.ROOT
REAL = {"bf16": "bf16", "q8": "q8", "q4_0": "q4"}
TEXT = "Write a Python function that returns the sum of two integers."
check = audit.check


def fixtures(destination):
    """Export only synthetic CPU weights. No Cargo build, binary execution or GPU calls."""
    import check_kora_rs_cpu as cpu

    cpu.torch.set_num_threads(2)
    check(cpu.torch.version.hip is None and cpu.torch.version.cuda is None, "Use a CPU-only PyTorch wheel")
    cpu.import_references(ROOT.parent / "kora_150m", ROOT.parent / "kora_v2")
    expected = json.loads((ROOT / "audit_vulkan.json").read_bytes())["fixtures"]
    if destination.exists():
        raise ValueError("For fixture generation choose a new --models directory")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        for size, cfg, seed in (("small", cpu.small_config(), 2251), ("full", cpu.km.Config(), 8251)):
            output = work / "fixtures" / size
            output.mkdir(parents=True)
            _, tok_path = cpu.tokenizer(work, cfg.vocab)
            model = cpu.make_model(cfg, seed)
            source = cpu.save_source(work, model, tok_path, "bf16")
            for mode in audit.MODES:
                path = output / (mode + ".bin")
                cpu.export(source, tok_path, path, mode)
                key = size + "/" + mode
                check(audit.digest(path) == expected[key]["sha256"], "fixture SHA-256 mismatch " + key)
                print("PASS", key, flush=True)
            del model
        (work / "fixtures").rename(destination)


def checkpoint(folder, fmt):
    return (folder / f"kora-150m-rlvr-{REAL[fmt]}.bin").resolve(strict=True)


def paired(before, after, model, case, reverse, prompt=None):
    order = [("before", before), ("after", after)]
    if reverse:
        order.reverse()
    pair = {}
    for key, path in order:
        row = rd.time_case(path, model, case, prompt=prompt)
        if case[3]:
            accepted = sum(r["accepted"] for r in row["runs"])
            offered = sum(r["offered"] for r in row["runs"])
            row.update(accepted=accepted, offered=offered, acceptance=accepted / max(1, offered))
        pair[key] = row
    a, b = pair["before"], pair["after"]
    check(a["prompt_tokens_per_lane"] == b["prompt_tokens_per_lane"], "prompt changed")
    if case[3]:
        check((a["accepted"], a["offered"]) == (b["accepted"], b["offered"]), "MTP drift")
    pair["speedup"] = b["median_tok_s"] / a["median_tok_s"]
    return pair


def inputs(args):
    signed = json.loads((ROOT / "audit_vulkan_pass2_clean.json").read_bytes())
    check(rd.lock_digest() == rd.LOCK, "lockfile changed")
    for key, path in (("before", args.before), ("after", args.exe)):
        check(audit.digest(path) == signed[key], f"{key} executable does not match the clean A/B report")
    paths = {}
    for fmt in audit.MODES:
        for path in (args.models / "full" / (fmt + ".bin"), checkpoint(args.release, fmt)):
            check(audit.digest(path) == signed["fixtures"][path.name], "wrong fixture " + path.name)
            paths[path.name] = path
    return signed, paths


def rerun(args):
    """Run both binaries in alternating order and keep a separate report."""
    signed, paths = inputs(args)
    data = {"before": signed["before"], "after": signed["after"],
            "fixtures": signed["fixtures"], "measurements": {}, "pass": False}
    for family in ("synthetic", "rlvr", "rlvr_text", "long_context"):
        rows = data["measurements"][family] = {}
        for i, fmt in enumerate(audit.MODES):
            if family == "long_context" and fmt != "q4_0":
                continue
            live = family.startswith("rlvr")
            model = paths[f"kora-150m-rlvr-{REAL[fmt]}.bin" if live else fmt + ".bin"]
            table = rows[fmt] = {}
            work = rd.WORK
            if family == "long_context":
                work = (("long", 1, 1984, False), ("long_spec", 1, 1984, True))
            elif family == "rlvr_text" or (live and fmt == "bf16"):
                work = rd.WORK[:2]
            for j, item in enumerate(work):
                table[item[0]] = paired(args.before, args.exe, model, item, (i + j) % 2,
                                        TEXT if family == "rlvr_text" else None)
                rd.write(args.out, data)
    inputs(args)
    data["pass"] = True
    rd.write(args.out, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("task", choices=("fixtures", "check-inputs", "rerun"))
    parser.add_argument("--models", type=Path, required=True, help="Synthetic fixture directory")
    parser.add_argument("--release", type=Path, help="Directory holding the three RLVR images")
    parser.add_argument("--before", type=Path, help="Preserved original Pass 1 executable")
    parser.add_argument("--exe", type=Path, help="Released Pass 2 executable")
    parser.add_argument("--out", type=Path, help="New report file, required for rerun")
    args = parser.parse_args()
    try:
        if args.task == "fixtures":
            fixtures(args.models)
            return
        if not (args.before and args.exe and args.release):
            parser.error("Provide --before, --exe and --release for the historical A/B check")
        if args.task == "check-inputs":
            inputs(args)
            print("PASS both binary hashes and all six input digests. No executable launched.")
            return
        if not args.out or args.out.exists() or args.out.suffix != ".json":
            parser.error("Supply a new --out report.json. Existing reports are never overwritten.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        for key in list(os.environ):
            if key.startswith("KORA_GPU_"):
                del os.environ[key]
        rerun(args)
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
