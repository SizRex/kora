"""Offline local ROCm training on the verified schedule, with optional resumable checkpoints."""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
import torch

import bench_rocm_pass3 as be
import rocm_fast_pass3 as f
from rocm_kernels_pass3 import (
    ROOT,
    WORK,
    baseline,
    build_id,
    check,
    dump,
    qualified_path,
)


def save(path, step, contract, completed):
    """Replace only the checkpoint at the explicit destination, after a full update."""
    torch.cuda.synchronize()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as file:
        torch.save(
            dict(
                model=step.model.state_dict(),
                optimizer=step.opt.state_dict(),
                contract=contract,
                completed=completed,
                cpu_rng=torch.get_rng_state(),
                rng=torch.cuda.get_rng_state(),
            ),
            file,
        )
        file.flush()
        os.fsync(file.fileno())
    tmp.replace(path)


def load(path, step, contract):
    data = torch.load(path, map_location="cpu", weights_only=True)
    check(data["contract"] == contract, "checkpoint model, schedule, build or precision mismatch")
    step.model.load_state_dict(data["model"], strict=True)
    step.opt.load_state_dict(data["optimizer"])
    torch.set_rng_state(data["cpu_rng"])
    torch.cuda.set_rng_state(data["rng"])
    return data["completed"]


def local_file(name):
    if name is None:
        return None
    path = Path(name).resolve()
    check(
        path.is_relative_to(ROOT) and path.suffix == ".pt" and not path.is_symlink(),
        "use a local .pt checkpoint in the lab",
    )
    return path


def train(args):
    from status_pass3 import windows_status

    start_utc = be.now()
    memory = be.WindowsMemory()
    try:
        dedicated, _, engines = memory.sample()
        check(dedicated and engines and max(dedicated.values()) < 2 * f.GIB, "GPU already occupied")
    finally:
        memory.close()
    baseline()
    preset = "strict" if args.strict else "p3"
    b = args.micro_b
    resume = local_file(args.resume)
    dest = local_file(args.save)
    check(dest is None or not dest.exists() or dest == resume, "existing checkpoint, use --resume")
    check(not args.strict or b == 6, "strict training uses B6 accumulation")
    if preset == "p3":
        qualified_path()
    be.qualified(args.model, preset, b)
    device = f.prepare_device()
    s = f.schedule(args.mib)
    limit = s.steps if args.steps is None else args.steps
    check(1 <= limit <= s.steps and args.every > 0, "invalid schedule range")
    contract = dict(
        model=args.model,
        arm=f.MODELS[args.model],
        preset=preset,
        schedule=s.sha256,
        cache=s.cache_digest,
        seed=f.SEED,
        batch=12,
        micro_b=b,
        T=1024,
        steps=s.steps,
        build=build_id() if preset == "p3" else "strict",
        implementation=be.provenance(),
    )
    if b == 12:
        temp = f.make(args.model, preset, 6)
        with temp.execute():
            x, y = s.get(0, "cuda")
            loss, norm = temp.run(x, y, s.x[0], 1, s.steps)
            torch.cuda.synchronize()
            check(math.isfinite(float(loss) + float(norm)), "invalid B6 warmup")
        del temp, x, y, loss, norm
        gc.collect()
    step = f.make(args.model, preset, b)
    completed = load(resume, step, contract) if resume else 0
    check(0 <= completed < limit, "no updates left in the requested interval")
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(f"{args.model} {preset} B{b} A{12 // b} {completed + 1}..{limit} of {s.steps} updates", flush=True)
    records = []

    # Match the benchmark's bounded phases. Never time a cold B6 step as steady-state throughput.
    def mark(name):
        if name in ("clip", "normuon", "sinkhorn", "adamw"):
            torch.cuda.synchronize()

    step.timer = mark
    with step.execute():
        for j in range(completed, limit):
            start = time.perf_counter()
            x, y = s.get(j, "cuda")
            loss, norm = step.run(x, y, s.x[j], j + 1, s.steps)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000.0
            loss, norm = float(loss), float(norm)
            check(
                math.isfinite(loss + norm)
                and norm > 0.0
                and (not records or (loss, norm) != (records[-1]["loss"], records[-1]["grad_norm"])),
                "invalid or stale statistics",
            )
            if b == 12 or (not args.strict and j > completed):
                check(elapsed < 500.0, f"slow step {j + 1} ({elapsed:.1f} ms)")
            counts = torch.stack(list(step.last_counts.values())).cpu()
            check(
                counts.shape == (8, 12) and (counts.sum(-1) == 2 * int(s.valid[j])).all(), "lost assignment"
            )
            records.append(
                dict(
                    step=j + 1,
                    valid=int(s.valid[j]),
                    loss=loss,
                    grad_norm=norm,
                    ms=elapsed,
                    minimum_count=int(counts.min()),
                )
            )
            if (j + 1) % args.every == 0 or j + 1 == limit or j == completed:
                print(f"{j + 1}/{s.steps} loss={loss:.8f} norm={norm:.8f} ms={elapsed:.2f}", flush=True)
            if (j + 1) % args.every == 0 or j + 1 == limit:
                status = windows_status(start_utc)
                if dest:
                    save(dest, step, contract, j + 1)
    import bench_rocm as p2bench

    p2bench.torch = torch
    report = dict(
        contract=contract,
        device=device,
        records=records,
        windows=status,
        peak_gib=torch.cuda.max_memory_allocated() / f.GIB,
        reserved_gib=torch.cuda.max_memory_reserved() / f.GIB,
        state=p2bench.digest_model(step.model),
        optimizer=p2bench.digest_state(step.opt),
    )
    dump(args.out, report)
    print("Final model SHA-256", report["state"], flush=True)


def model_name(value):
    if value in f.MODELS:
        return value
    try:
        _, flags = f.arms.resolve_arm(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not flags:
        return "F0"
    if flags == f.arms.resolve_arm(f.CHAMPION)[1]:
        return "Champion"
    raise argparse.ArgumentTypeError("?????????????? F0 ? CUSTOM:c1+h2+h3+h5+n2+n4+g3")


def main():
    parser = argparse.ArgumentParser(description="????????? ???????? Kora ?? Radeon RX 7900 XTX")
    parser.add_argument(
        "--model", type=model_name, default="Champion", help="F0, Champion ??? ?????? ??? Champion"
    )
    parser.add_argument("--micro-b", choices=(6, 12), type=int, default=6)
    parser.add_argument("--mib", choices=(64, 256), type=int, default=64)
    parser.add_argument("--steps", type=int, help="???????????? ????? ???? N, ???????? ?????? ??????????")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--every", type=int, default=100)
    parser.add_argument("--out", type=Path, default=WORK / "training.json")
    args = parser.parse_args()
    check(
        args.out.resolve().is_relative_to(ROOT) and args.out.suffix == ".json", "use a lab-local JSON report"
    )
    train(args)


if __name__ == "__main__":
    rc = 1
    try:
        main()
        rc = 0
    except SystemExit as exc:
        rc = int(exc.code or 0)
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
