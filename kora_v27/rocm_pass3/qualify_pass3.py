"""Qualify one local build in sequence. Never overlap two ROCm workers."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys

from bench_rocm import WindowsMemory
from rocm_kernels_pass3 import ROOT, WORK, build_id, check, dump, engine_hash
from status_pass3 import windows_status


def now():
    return dt.datetime.now(dt.UTC).isoformat()


def execute(args):
    env = dict(
        os.environ,
        HIP_VISIBLE_DEVICES="0",
        ROCR_VISIBLE_DEVICES="0",
        KORA_CACHE_ONLY="1",
        PYTHONDONTWRITEBYTECODE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
    )
    cmd = [sys.executable, "-B", "-X", "utf8", "-u", *args]
    print(" ".join(args), flush=True)
    p = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        log = p.communicate(timeout=240)[0].decode("utf-8", "replace")
        if p.returncode:
            raise RuntimeError(log[-4800:])
        if "--guard" in args:
            for line in log.splitlines():
                if line.startswith(("F0 ", "Champion ", "route-conditioned")):
                    print(" ", line, flush=True)
        else:
            print(" ", log.splitlines()[-1] if log.strip() else "OK", flush=True)
    finally:
        if p.poll() is None:
            subprocess.run(
                ["taskkill.exe", "/PID", str(p.pid), "/T", "/F"],
                check=False,
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            p.wait(timeout=15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume", action="store_true", help="reuse complete guards with the same build and engine"
    )
    args = parser.parse_args()
    start = now()
    execute(["rocm_kernels_pass3.py", "--build"])
    execute(["contracts_pass3.py"])
    execute(["check_rocm_pass3.py"])
    engine = engine_hash()

    def stage(path, cmd):
        check(engine_hash() == engine, "code changed during qualification")
        if args.resume and path.is_file():
            known = json.loads(path.read_text(encoding="utf-8"))
            if known.get("engine_hash") == engine and known.get("build_id") == build_id():
                if (
                    "models" not in known
                    and ("components" not in path.name or len(known["runs"]) == 2)
                    and known.get("exact", True)
                ):
                    print("Checked", path.name, flush=True)
                    return
        memory = WindowsMemory()
        try:
            dedicated, _, engines = memory.sample()
            check(dedicated and engines and max(dedicated.values()) < 2 * 1024**3, "GPU already occupied")
        finally:
            memory.close()
        execute(cmd)
        windows_status(start)

    for b in (2, 6, 12):
        stage(WORK / f"components_{b}.json", ["components_pass3.py", "--b", str(b)])
        for name in ("F0", "Champion"):
            stage(
                WORK / f"guard_{name}_{b}_all.json",
                ["check_rocm_pass3.py", "--guard", str(b), "--model", name],
            )
    for name in ("F0", "Champion"):
        stage(
            WORK / f"batch_{name}_p3.json", ["check_rocm_pass3.py", "--model", name, "--batch-parity", "p3"]
        )
    check(engine_hash() == engine, "code changed during qualification")
    dump(
        WORK / "qualified.json",
        dict(
            build_id=build_id(), engine_hash=engine, start=start, finish=now(), windows=windows_status(start)
        ),
    )
    print("Qualified", engine, flush=True)


if __name__ == "__main__":
    main()
