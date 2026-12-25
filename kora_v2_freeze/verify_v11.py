"""Verify the extracted CPU release or its ZIP with the standard library only."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import re
import struct
import zipfile
from pathlib import Path, PurePosixPath

from v11_contract import EXPECTED, LOCAL, NAMES, PAYLOAD, PLOTS

ROOT = Path(__file__).resolve().parent
ARCHIVE = "ByteJEPA-Kora-v3-MoE-Freeze-CPU.zip"
SHA = "SHA256SUMS.txt"
DATA = ("bootstrap.json", "replication.json", "results.json", "grouped.json", "wall_clock.json")
OUTPUTS = ("native.json", "flex28.json", "training.json", *("synthetic/" + n for n in (*PLOTS, *DATA)))
CONTENTS = (*sorted((*PAYLOAD, *LOCAL, *OUTPUTS, "audit.json")), SHA)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def numerical_digest(row):
    """Fingerprint a measured row with only clocks and derived speed removed."""
    timing = {"seconds", "train_seconds", "setup_seconds", "probe_seconds", "tok_s",
              "all_tok_s", "first_update_seconds", "optimizer_seconds"}

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in timing}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return sha(json.dumps(strip(row), sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def check_text(name, text):
    require(text.isascii(), f"non-ASCII text in {name}")
    require(not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text), f"local drive path in {name}")


def check_png(name, raw):
    require(raw.startswith(b"\x89PNG\r\n\x1a\n") and raw[-8:-4] == b"IEND", f"PNG stream {name}")
    require(struct.unpack(">II", raw[16:24]) == (2160, 1215), f"PNG geometry {name}")
    i = 8
    while i < len(raw):
        size = int.from_bytes(raw[i:i + 4], "big")
        kind = raw[i + 4:i + 8]
        if kind in (b"tEXt", b"iTXt"):
            check_text(name, raw[i + 8:i + 8 + size].decode("utf-8"))
        require(kind != b"zTXt", f"uninspected compressed metadata {name}")
        i += size + 12
    require(i == len(raw), f"PNG length {name}")


def read(path):
    if path.is_dir():
        payload = {}
        for name in CONTENTS:
            item = path / name
            require(item.resolve().is_relative_to(path.resolve()) and not item.is_symlink(),
                    f"unsafe local member {name}")
            payload[name] = item.read_bytes()
        return payload
    require(path.stat().st_size <= 64 * 1024**2, "oversize ZIP")
    sidecar = path.with_suffix(".zip.sha256")
    if sidecar.exists():
        require(sidecar.read_text(encoding="ascii").strip() == f"{sha(path.read_bytes())}  {path.name}",
                "archive digest mismatch")
    with zipfile.ZipFile(path) as z:
        require(tuple(z.namelist()) == CONTENTS, "unexpected ZIP inventory or order")
        require(sum(x.file_size for x in z.infolist()) < 128 * 1024**2, "oversize expanded payload")
        require(z.testzip() is None, "corrupt ZIP")
        require(all(item.date_time == (2026, 12, 24, 0, 0, 0) for item in z.infolist()),
                "varying ZIP timestamp")
        return {name: z.read(name) for name in CONTENTS}


def pack(data):
    """Fixed order, metadata and compression for the same measured input files."""
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED, compresslevel=7) as z:
        for name in CONTENTS:
            item = zipfile.ZipInfo(name, (2026, 12, 24, 0, 0, 0))
            item.create_system = 3
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o644 << 16
            z.writestr(item, data[name])
    return stream.getvalue()


def verify(path, *, reproducible=False):
    data = read(path)
    require(len(data) == len(set(CONTENTS)) == len(CONTENTS), "duplicate members")
    manifest = "".join(f"{sha(data[name])}  {name}\n" for name in CONTENTS[:-1])
    require(manifest.encode("ascii") == data[SHA], "member checksum mismatch")
    for name, raw in data.items():
        check_text(name, name)
        require(not PurePosixPath(name).is_absolute() and ".." not in name.split("/"), name)
        if name.endswith(".png"):
            check_png(name, raw)
            continue
        text = raw.decode("ascii")
        check_text(name, text)
        if name.endswith(".py"):
            tree = ast.parse(text, filename=name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    check_text(name, node.value)
        if name.endswith(".json"):
            decoded = json.loads(raw)
            check_text(name, json.dumps(decoded, ensure_ascii=False, allow_nan=False))

    report = json.loads(data["audit.json"])
    require(report["status"] == "PASS" and report["device"] == "cpu", "audit not complete")
    require(report["torch"] == "2.14.1+cpu" and report["cu"] == report["cli_calls"] ==
            report["real_dataset_downloads"] == 0 and not report["cuda_executed"], "CPU boundary")
    require(report["sources"] == {p: sha(data[p]) for p in (*PAYLOAD, *LOCAL)}, "source evidence")
    require(report["outputs"] == {p: sha(data[p]) for p in OUTPUTS}, "result evidence")
    h = hashlib.sha256()
    for name in PAYLOAD:
        h.update(name.encode())
        h.update(hashlib.sha256(data[name]).digest())
    require(h.hexdigest() == report["source_sha"], "G4 payload identity")
    summary = report["summary"]
    tests = report["tests"]
    require(report["passed"] == summary["passed"] == len(tests) == len({t["name"] for t in tests})
            and summary["failed"] == 0 and all(t["status"] == "PASS" for t in tests),
            "missing or failed case")
    require(summary["m1_parity"] and summary["native_compile_flex"] and summary["torch214_grouped"],
            "missing archived or compiler evidence")
    require(summary["associative_recall"] == 64 and summary["leakage"] == summary["dropped"] == 0,
            "causality or routing failure")
    require(max(summary["cache_max"], summary["bf16_cache_max"]) <= 1e-5, "cache tolerance")
    require(max(summary["muon_max"], summary["headwise_max"], summary["sinkhorn_max"]) <= 1e-6,
            "optimizer tolerance")
    require(summary["finite_updates"] >= 60 and summary["native_grouped_updates"] >= 60,
            "insufficient full-size CPU updates")
    archived = json.loads(data["reference/archive.json"])["moe"]
    require(report["archived_m1"]["archive_sha256"] == archived["sha256"], "control provenance")
    for file, value in archived["files"].items():
        require(sha(data["reference/" + file]) == value, f"reference changed {file}")
    costs = list(csv.DictReader(io.StringIO(data["costs.csv"].decode("ascii"))))
    require([c["model"] for c in costs] == list(NAMES), "cost order")
    results = json.loads(data["synthetic/results.json"])
    grouped = json.loads(data["synthetic/grouped.json"])
    if "timing_recheck" in report:
        for name in NAMES[:2]:
            repeat = report["timing_recheck"]["arms"][name]
            require(repeat["numerical_sha256"] == numerical_digest(results[name]), f"retimed outputs {name}")
            require(repeat["retained_seconds"] == results[name]["train"]["seconds"], f"retimed clock {name}")
    native = json.loads(data["native.json"])
    backward = json.loads(data["flex28.json"])
    require(native["torch"] == "2.14.1+cpu" and native["backend"] == "inductor" and
            backward["torch"] == "2.8.0+cpu" and backward["backend"] == "aot_eager", "compiler versions")
    for i, (name, c) in enumerate(zip(NAMES, costs, strict=True)):
        keys = ("params", "active_params", "matrix_plus_conv_token", "train_total_matrix_token")
        require(tuple(int(c[k]) for k in keys) == EXPECTED[name], f"cost totals {name}")
        require(int(c["kv_all_bf16_bytes"]) == (6815744 if i == 3 else 12845056 if i == 4 else 13893632),
                f"KV allocation {name}")
        require(int(c["fast_bf16_bytes"]) == (16384 if i == 2 else 0), f"fast allocation {name}")
        require(int(c["counted_train_total"]) == int(c["train_total_matrix_token"]) and
                int(c["counted_inference"]) + 98304 == int(c["matrix_plus_conv_token"]), f"counter {name}")
        require(results[name]["synthetic"] and results[name]["draft"]["applicable"] is (i != 4),
                f"draft status {name}")
        require(report["models"][name]["train"] == results[name]["train"] and
                report["models"][name]["grouped_train"] == grouped[name], f"training {name}")
        for train in (results[name]["train"], grouped[name]):
            require(train["context"] == 1024 and train["batch"] == 1 and
                    train["trainable_tensors"] == train["tensors_with_nonzero_grad"] and
                    all(math.isfinite(pt["objective"]) and pt["gradient_norm"] > 0
                        for pt in train["history"]), f"finite gradients {name}")
        entry = native["models"][name]
        require(entry["masks"] == (2 if i == 3 else 1) and entry["future"] == entry["cross_bos"] == 0
                and entry["semantic_slot_diff"] == entry["expert_id_diff"] == 0, f"Flex masks {name}")
        require(backward["models"][name]["gradient_error"] <= 1e-5, f"Flex gradient {name}")
    if reproducible:
        expected = pack(data)
        original = (path / ARCHIVE) if path.is_dir() else path
        require(original.read_bytes() == expected, "repacked ZIP differs from the original")
    print(f"PASS {len(CONTENTS)} members, {len(tests)} checks, {summary['finite_updates']} core updates")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("path", nargs="?", type=Path, default=ROOT)
    parser.add_argument("--reproducible", action="store_true", help="compare a byte-for-byte rebuild")
    parser.add_argument("--repack", type=Path, help="write a fresh ZIP from verified files, no overwrite")
    args = parser.parse_args()
    missing = next((name for name in CONTENTS if not (args.path / name).is_file()), None) if args.path.is_dir() else None
    if not args.path.exists() or missing or (args.reproducible and args.path.is_dir() and not (args.path / ARCHIVE).is_file()):
        parser.error(f"Missing {missing or (ARCHIVE if args.path.is_dir() else args.path)}. "
                     "Pass the complete CPU ZIP, extract it, or follow README.md 'Reproduce the offline release' "
                     "(native, Flex 2.8 and training checks, then check_v11_cpu.py --package).")
    data = verify(args.path, reproducible=args.reproducible)
    if args.repack:
        blob = pack(data)
        with args.repack.open("xb") as f:
            f.write(blob)
        print(sha(blob), args.repack.name)


if __name__ == "__main__":
    main()
