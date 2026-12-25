"""Qualify one local build in sequence. Never overlap two ROCm workers."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys

import arena_cache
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


def cpu_checks(args):
    """No device queries, GPU workers or qualified.json in this path."""
    os.environ.update(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
    import torch

    torch.set_num_threads(2)
    import bench_rocm
    import check_rocm_pass3
    import contracts_pass3
    import rocm_kernels_pass3 as kernels

    kernels.check_prototypes()
    src, _, abi = kernels.pass2_sources()
    print(f"PASS Pass 2 source manifest ({len(src['source_sha256'])} files, "
          f"{len(src['matched_dream_sources'])} v11 dependencies), ABI {len(abi)} + {len(kernels.ABI)} kernels")
    bench_rocm.imports()
    torch.set_num_threads(2)
    import mobius_and_t0d2
    import profile_rocm
    import run_mobius_t0d2

    check_rocm_pass3.static(sources_only=True)
    print("PASS Wave 8 imports and static bounds")
    if args.cache_root is not None:
        for mib in arena_cache.SCHEDULES:
            s = contracts_pass3.f.schedule(mib, args.cache_root)
            print(f"PASS {mib} MiB schedule {s.sha256} ({s.steps} steps, {s.tokens} targets)")
    for name in contracts_pass3.f.MODELS:
        result = contracts_pass3.contract(name)
        print(f"PASS {name} contract: {result['parameters']} stored, {result['active']} active")
    if args.rebuild:
        previous = kernels.baseline(rebuild=True)
        current = kernels.build(rebuild=True)
        print("PASS Pass 2 ELF and", previous["object_origin"], "SHA-256", previous["object"]["sha256"])
        print("PASS Pass 3 ELF and local SHA-256", current["sha256"])
    check(not torch.cuda.is_initialized(), "unexpected device initialization")
    print("PASS CPU only. Hardware qualification and trajectories require a separate run.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume", action="store_true", help="reuse complete guards with the same build and engine"
    )
    parser.add_argument("--cpu-only", action="store_true", help="Source, ABI, import and model checks without GPU")
    parser.add_argument("--rebuild", action="store_true", help="Offline synthesis and verification of both code objects")
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    arena_cache.select_cache(args)
    if args.cpu_only:
        if args.resume:
            parser.error("--resume is only for hardware qualification")
        try:
            cpu_checks(args)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    if not os.environ.get("HIP_VISIBLE_DEVICES") or not os.environ.get("ROCR_VISIBLE_DEVICES"):
        parser.error("Use --cpu-only for offline checks. Hardware qualification requires visible gfx1100 device 0.")
    import rocm_fast_pass3 as fast

    fast.schedule(cache_root=args.cache_root)
    start = now()
    execute(["rocm_kernels_pass3.py", "--rebuild" if args.rebuild else "--build"])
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
    from bench_rocm_pass3 import verified_control

    execute(["bench_rocm_pass3.py", "--models", "F0", "--presets", "p2", "--repeat", "1",
             "--steps", "20", "--warmup", "4", "--out", str(WORK / "pass2_control.json")])
    control_sha = verified_control()
    check(engine_hash() == engine, "code changed during qualification")
    dump(
        WORK / "qualified.json",
        dict(
            build_id=build_id(), engine_hash=engine, control_sha256=control_sha,
            start=start, finish=now(), windows=windows_status(start)
        ),
    )
    print("Qualified", engine, flush=True)


if __name__ == "__main__":
    main()
