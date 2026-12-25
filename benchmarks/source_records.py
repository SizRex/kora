"""Record public, LF-normalized source identities separately from historical lab reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for variable in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[variable] = ""
os.environ["OMP_NUM_THREADS"] = "2"

import torch

torch.set_num_threads(2)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PASS3 = ROOT / "kora_v27/rocm_pass3"
OUTPUT = HERE / "public_sources.json"
sys.path[:0] = [str(ROOT / sub) for sub in ("kora_v25", "kora_v27", "kora_v27/rocm_pass3", "kora_rlvr")]

import arena_run
import rocm_kernels_pass3 as kernels
import run_kora_rlvr
import v25_pilot


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def record():
    old_v25 = load("kora_v25_dream/audit_v25_dream_cpu.json")["proofs"]["H_GroupedABI_And_Driver"]
    old_pass3 = load("kora_v27_wave10_11/audit_rocm_pass3.json")["integrity"]
    original = kernels.pass2_sources()[0]
    v25 = ROOT / "kora_v25"
    inventory = {name: sha(path) for name, path in run_kora_rlvr.inventory().items()}
    public_p3 = {name: sha(PASS3 / name) for name in old_pass3["pass3_sources"]}
    return dict(
        schema=1, public_import_base="1126e5f1f5063ed99f8f8178763f806071ec52f0",
        v25=dict(historical_files=old_v25["driver_payload_files"], historical_sha256=old_v25["driver_dry_run_sha"],
                 public_files={f: sha(v25 / f) for f in v25_pilot.V25_PAYLOAD},
                 public_sha256=v25_pilot.v25_source_sha(v25)),
        wave_runner_sha256=arena_run.fingerprint(),
        pass2=dict(historical_sources=original["historical_source_sha256"],
                   public_sources=original["source_sha256"], port_manifest_sha256=sha(PASS3 / "pass2_port.json"),
                   portable_object_sha256=kernels.PORT_P2_SHA),
        pass3=dict(historical_engine_sha256=old_pass3["engine_hash"], public_engine_sha256=kernels.engine_hash(),
                   public_build_id=kernels.build_id(), portable_object_sha256=kernels.PORT_P3_SHA,
                   public_sources=public_p3, additional_sources={"arena_cache.py": sha(PASS3 / "arena_cache.py")},
                   changed_from_lab=sorted(k for k, v in public_p3.items() if old_pass3["pass3_sources"][k] != v)),
        rlvr=dict(historical_sha256=load("kora_150m_rlvr_summary.json")["source_sha256"],
                  public_sha256=hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest(),
                  public_files=inventory),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update the public record only after reviewing changes")
    args = parser.parse_args()
    current = record()
    if args.write:
        OUTPUT.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    elif not OUTPUT.is_file() or current != load(OUTPUT.name):
        raise SystemExit("Public source drift. Review the diff before updating public_sources.json.")
    for name in ("v25", "rlvr"):
        print(f"{name}: {len(current[name]['public_files'])} files, SHA-256 {current[name]['public_sha256']}")
    print("Wave runner SHA-256", current["wave_runner_sha256"])
    print("Pass 3 engine SHA-256", current["pass3"]["public_engine_sha256"])
    print("PASS public source record. Historical measurements unchanged.")


if __name__ == "__main__":
    main()
