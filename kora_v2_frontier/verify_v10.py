"""Standard-library integrity and evidence checks for an extracted Step 15 release."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

from v10_contract import LOCAL, NAMES, PAYLOAD, PLOTS, digest, source_sha

ROOT = Path(__file__).resolve().parent
ARCHIVE = "ByteJEPA-Kora-v3-Arena-CPU.zip"
EXPECTED = set(PAYLOAD) | set(LOCAL) | {
    "audit.json", "native.json", "cpu_speed.json", "synthetic/bootstrap.json",
    "synthetic/v10_calibration.png", "synthetic/v10_calibration_dark.png",
    "synthetic/replication.json", "synthetic/results.json", *("synthetic/" + p for p in PLOTS)
}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def verify():
    from run_v10_kora_v3 import check_audit, options, pilot_argv

    sums = {}
    manifest = ROOT / "SHA256SUMS.txt"
    for line in manifest.read_text(encoding="ascii").splitlines():
        sha, name = line.split("  ", 1)
        require(name in EXPECTED and name not in sums, "unexpected file " + name)
        file = ROOT / name
        require(not file.is_symlink() and file.resolve().is_relative_to(ROOT), "redirected file")
        require(digest(file) == sha, "SHA-256 mismatch " + name)
        sums[name] = sha
        if not name.endswith(".png"):
            text = file.read_text(encoding="ascii")
            require(not re.search(r"(?<![a-zA-Z0-9])[a-zA-Z]:[\\/]", text), "local drive path")
            if name.endswith(".json"):
                require(json.dumps(json.loads(text), ensure_ascii=False).isascii(), "escaped characters")
    require(sums.keys() == EXPECTED, "release file inventory mismatch")
    check_audit()
    data = json.loads((ROOT / "audit.json").read_text(encoding="ascii"))
    require(data["passed"] == len(data["tests"]) and all(t["status"] == "PASS" for t in data["tests"]),
            "incomplete audit")
    require(list(data["models"]) == list(NAMES) and data["cli_calls"] == data["cu"] == 0, "offline scope")
    require(data["summary"]["online_recall"] == 1 and data["summary"]["fast_transaction_max"] <= 1e-5,
            "fast-weight failure")
    require(data["summary"]["total_full_size_updates"] == 122 and data["summary"]["finite_updates"] == 60,
            "update accounting")
    require(data["packed_trajectory"]["targets"] == 147456 and data["wy_model"]["maximum"] <= 1e-5,
            "missing packed replay or model parity")
    require(data["calibration"]["optimizer_saved_bytes"] == 67_110_912,
            "balanced optimizer state")
    require(data["driver"]["real_cli_calls"] == 0 and data["driver"]["atomic_snapshots"] == 5,
            "driver evidence")
    rows = list(csv.DictReader(io.StringIO((ROOT / "costs.csv").read_text("ascii"))))
    require([r["model"] for r in rows] == list(NAMES), "cost model inventory")
    for row in rows:
        item = data["models"][row["model"]]
        require(item["train"]["steps"] == 12 and item["train"]["context"] == 1024, "training size")
        require(row == {k: str(v) for k, v in item["cost"].items()}, "cost evidence disagreement")
        require(int(row["params"]) == 60_310_672 and int(row["kv_all_bf16_bytes"]) == 13_893_632,
                "matched budget failure")
    for mib in ("256", "512"):
        args = options(["--models", "D0", "D1", "D2", "D3", "D4", "--mib", mib, "--compile",
                        "--keep-forever", "--reuse-data-from", "/content/shared_cache_v7"])
        require(not args.execute and args.models == list(NAMES) and "--compile" in pilot_argv(args, "test"),
                "driver contract")
    archive = ROOT / ARCHIVE
    if archive.is_file():
        adjacent = (ROOT / (ARCHIVE + ".sha256")).read_text(encoding="ascii").strip()
        require(adjacent == digest(archive) + "  " + ARCHIVE, "archive checksum")
        with zipfile.ZipFile(archive) as z:
            require(z.namelist() == sorted(EXPECTED) + [manifest.name] and not z.testzip(), "ZIP inventory")
            for name in z.namelist():
                require(hashlib.sha256(z.read(name)).hexdigest() == digest(ROOT / name), "ZIP mismatch")
    print("PASS", len(sums), "hashed files,", len(rows), "models,", data["passed"], "audit checks")
    print("Payload SHA-256", source_sha(ROOT))
    if archive.is_file():
        print("Archive SHA-256", digest(archive))


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    missing = [name for name in ("SHA256SUMS.txt", *sorted(EXPECTED)) if not (ROOT / name).is_file()]
    if missing:
        sys.exit(f"Missing {missing[0]}. Extract the entire CPU ZIP or follow README.md "
                 "'Reproducing the CPU audit' (native_cpu.cmd, then check_v10_cpu.py --require-native --package).")
    verify()
