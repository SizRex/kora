"""Serial, phase-fenced benchmark. Every measured run has a new Windows process."""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime as dt
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
import arena_cache
from bench_rocm import WindowsMemory
from rocm_kernels_pass3 import (
    ROOT,
    WORK,
    baseline,
    build_id,
    check,
    dump,
    engine_hash,
    qualified_path,
    sha,
)
from status_pass3 import windows_status

GIB = 1024**3


def now():
    return dt.datetime.now(dt.UTC).isoformat()


def checksum(files):
    return {f.name: sha(f.read_bytes()) for f in files}


def provenance():
    return checksum(
        [
            ROOT / f
            for f in (
                "rocm_fast.py",
                "rocm_ops.hip",
                "rocm_kernels.py",
                "rocm_fast_pass3.py",
                "rocm_kernels_pass3.py",
                "bench_rocm_pass3.py",
                "check_rocm_pass3.py",
                "rocm_copy_pass3.py",
                "rocm_optim_pass3.py",
                "attention_pass3.py",
                "rocm_trunk_pass3.py",
                "batch_pass3.py",
                "semantic_pass3.py",
            )
        ]
        + [(ROOT.parents[1] / "kora_v25") / f for f in ("v25_arms.py", "v25_optim.py")]
        + list(ROOT.glob("rocm_ops_pass3*.hip"))
    )


def verified_control():
    """The portable ELF must reproduce all F0 metrics and both state hashes at step 20."""
    path = WORK / "pass2_control.json"
    check(path.is_file(), "Missing F0 trajectory. Run qualify_pass3.py on the target device.")
    control = json.loads(path.read_text(encoding="utf-8"))
    old = json.loads((ROOT / "audit_rocm_pass2.json").read_text(encoding="utf-8"))
    reference = next(r for r in old["paired"]["runs"]
                     if r["model"] == "F0" and r["preset"] == "fast" and r["micro_batch"] == 6)
    check(control.get("completed") and control["engine_hash"] == engine_hash()
          and len(control["runs"]) == 1, "stale Pass 2 control")
    row = control["runs"][0]
    check(row["model"] == "F0" and row["preset"] == "p2" and row.get("previous_pass2_trajectory")
          and row["metrics"] == reference["metrics"][:20]
          and all(row[k] == reference[k] for k in ("state_sha256", "optimizer_sha256")),
          "Pass 2 F0 trajectory mismatch")
    return sha(path.read_bytes())


def training_guard(name, preset, b):
    """Common gate for the standalone trainer and both Wave runners, before CUDA initialization."""
    path = WORK / "qualified.json"
    check(path.is_file(), "Missing hardware qualification. Run qualify_pass3.py on the target device.")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    check(receipt["engine_hash"] == engine_hash() and receipt["build_id"] == build_id()
          and receipt.get("control_sha256") == verified_control(), "stale qualification, rerun qualify_pass3.py")
    qualified(name, preset, b)
    memory = WindowsMemory()
    try:
        dedicated, _, engines = memory.sample()
        check(dedicated and engines and max(dedicated.values()) < 2 * GIB, "GPU already occupied")
    finally:
        memory.close()


def qualified(name, preset, b):
    baseline()
    binary = sha(qualified_path().read_bytes())
    engine = engine_hash()
    for batch in (2, 6, 12):
        p = WORK / f"guard_{name}_{batch}_all.json"
        g = json.loads(p.read_text(encoding="utf-8"))
        check(
            g["static_verified"] and g["model"] == name and g["shape"] == [batch, 64 if batch == 2 else 1024],
            "unverified shape",
        )
        r = g["runs"][preset]
        check(
            r["max_hip_ms"] < 50.0 and r["max_aten_wait_ms"] < 50.0 and r["lost"] == 0, "unverified timings"
        )
        check(
            g.get("engine_hash") == engine and g.get("build_id") == build_id()
            and g.get("binary") == binary and g.get("schedule") == arena_cache.SCHEDULES[64][0],
            "re-qualify the changed training path",
        )
        comp = json.loads((WORK / f"components_{batch}.json").read_text(encoding="utf-8"))
        check(
            comp["engine_hash"] == engine and comp["build_id"] == build_id()
            and comp["runs"][name]["max_hip_ms"] < 50.0,
            "missing component guard",
        )
        check(
            g["checks"]["strict"]["grad"]["max_diff"] == 0.0
            and g["checks"]["strict"]["logits"]["max_diff"] == 0.0,
            "strict reference failed",
        )
    if b == 12:
        evidence = json.loads((WORK / f"batch_{name}_{preset}.json").read_text(encoding="utf-8"))
        check(
            evidence["exact"]
            and evidence["loss_abs"] == evidence["norm_abs"] == 0.0
            and all(evidence[k]["max_diff"] == 0.0 for k in ("grad", "logits", "weights", "optimizer"))
            and evidence["engine_hash"] == engine
            and (preset != "p3" or evidence.get("build_id") == build_id())
            and evidence["B12A1"]["max_hip_ms"] < 50.0
            and evidence["B12A1"]["peak_reserved_gib"] < 13.5,
            "native B12 timing requires exact parity with B6x2",
        )


def summary(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[f"{r['model']}_B{r['micro_batch']}_{r['preset']}"].append(r)
    result = {}
    for key, group in groups.items():
        stats = {
            k: statistics.median(r[k] for r in group)
            for k in ("tok_s", "ms_step", "opt_ms", "loss_1", "loss_last", "grad_norm_1", "grad_norm_last")
        }
        stats.update({k: max(r[k] for r in group) for k in ("allocated_gib", "reserved_gib")})
        stats.update(
            n=len(group),
            tok_s_min=min(r["tok_s"] for r in group),
            tok_s_max=max(r["tok_s"] for r in group),
            loss_norm_routes_equal=all(r["metrics"] == group[0]["metrics"] for r in group),
            model_hashes_equal=len({r["state_sha256"] for r in group}) == 1,
            optimizer_hashes_equal=len({r["optimizer_sha256"] for r in group}) == 1,
            phases={k: statistics.median(r["phases"][k] for r in group) for k in group[0]["phases"]},
        )
        result[key] = stats
    return result


def worker(name, preset, b, steps, warmup):
    import torch

    import bench_rocm as be
    import rocm_fast_pass3 as f

    be.torch = torch
    qualified(name, preset, b)
    s = f.schedule()
    device = f.prepare_device()
    check(0 <= warmup < steps <= s.steps and b in (6, 12), "invalid run")
    check(int(s.valid[:steps].min()) == 12288, "include complete batches only")
    if b == 12:
        primer = f.make(name, preset, 6)
        with primer.execute():
            x, y = s.get(0, "cuda")
            loss, norm = primer.run(x, y, s.x[0], 1, s.steps)
            torch.cuda.synchronize()
            check(math.isfinite(float(loss) + float(norm)), "nonfinite B6 warmup")
        del primer, x, y, loss, norm
        gc.collect()
    if preset in ("eager", "strict") and b == 12:
        torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()
    step = f.make(name, preset, b, checkpoint=b == 12 and preset in ("eager", "strict"))
    metrics, raw, phase_rows = [], [], []
    begin = now()
    stages = ("forward", "backward", "clip", "normuon", "sinkhorn", "adamw", "commit")

    def timer(key):
        nonlocal last
        if key in stages:
            torch.cuda.synchronize()
            at = time.perf_counter()
            phases[key] += 1000 * (at - last)
            last = at

    step.timer = timer
    torch.cuda.synchronize()
    with step.execute():
        for i in range(steps):
            if i == warmup:
                torch.cuda.synchronize()
                start = time.perf_counter()
            phases = collections.defaultdict(float)
            last = t = time.perf_counter()
            x, y = s.get(i, "cuda")
            loss, norm = step.run(x, y, s.x[i], i + 1, s.steps)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - t) * 1000
            pair = (float(loss), float(norm))
            check(math.isfinite(sum(pair)) and pair[1] > 0, f"nonfinite/empty update {i + 1}")
            check(not raw or pair != raw[-1][0], f"stale values at {i + 1}")
            if b == 12 or (i >= warmup and preset in ("p2", "p3")):
                check(elapsed < 500.0, f"slow training step {i + 1}: {elapsed:.1f} ms")
            raw.append((pair, step.last_counts, elapsed))
            phase_rows.append(dict(phases))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / GIB
    reserved = torch.cuda.max_memory_reserved() / GIB
    check(reserved < 13.5, "high reservation")
    for i, ((loss, norm), hist, _) in enumerate(raw):
        counts = torch.stack(list(hist.values())).cpu()
        check(counts.shape == (8, 12) and (counts.sum(-1) == 24576).all(), "lost expert routes")
        metrics.append(
            dict(
                step=i + 1,
                loss=loss,
                grad_norm_before_clip=norm,
                count_sha256=sha(counts.numpy().tobytes()),
                min_count=int(counts.min()),
                max_count=int(counts.max()),
                dead_experts=int((counts == 0).sum()),
            )
        )
    # Audit is outside the throughput interval and outside the recorded memory peak.
    for p in step.model.parameters():
        check(p.grad is not None, "missing gradient")
    for kind, tensors in (
        ("parameter", list(step.model.parameters())),
        ("gradient", [p.grad for p in step.model.parameters()]),
    ):
        for j in range(0, len(tensors), 16):
            check(bool(torch.stack([torch.isfinite(p).all() for p in tensors[j : j + 16]]).all()), kind)
    weights = be.digest_model(step.model)
    optimizer = be.digest_state(step.opt)
    torch.cuda.synchronize()
    averages = {k: statistics.mean(r[k] for r in phase_rows[warmup:]) for k in stages}
    opt = sum(averages[k] for k in ("normuon", "sinkhorn", "adamw"))
    tokens = int(s.valid[warmup:steps].sum())
    record = dict(
        model=name,
        arm=f.MODELS[name],
        preset=preset,
        micro_batch=b,
        accum=12 // b,
        batch=12,
        T=1024,
        steps=steps,
        warmup=warmup,
        tokens=tokens,
        seconds=seconds,
        seed=f.SEED,
        schedule=s.sha256,
        cache_generation=s.cache_digest,
        schedule_steps=s.steps,
        schedule_tokens=s.tokens,
        prefix_mib=s.mib,
        pid=os.getpid(),
        device=device,
        start_utc=begin,
        finish_utc=now(),
        phase_barriers=True,
        allocated_gib=peak,
        reserved_gib=reserved,
        opt_ms=opt,
        tok_s=tokens / seconds,
        ms_step=seconds * 1000 / (steps - warmup),
        phases=averages,
        by_step=phase_rows,
        wall_ms=[r[2] for r in raw],
        loss_1=raw[0][0][0],
        loss_last=raw[-1][0][0],
        grad_norm_1=raw[0][0][1],
        grad_norm_last=raw[-1][0][1],
        metrics=metrics,
        all_finite=True,
        state_sha256=weights,
        optimizer_sha256=optimizer,
        settings=dataclasses.asdict(step.options),
        assignments=steps * 8 * 24576,
        dropped=0,
        b6_primed=b == 12,
    )
    if preset == "p3":
        record["native"] = dict(
            engram=8 if step.model.has_skiphash else 2,
            copy_tile=step.model._copy_tile,
            ce_tile=step.model._ce_tile,
            depth_handoff=step.model._depth_accumulation,
            gated_qkv=step.model.layers[0]._gated_qkv,
            attention="HIP 8:4",
            hc_canon=step.model._entry,
            expert_epilogue=step.model._squared_experts,
            muon_shapes=step.muon.shapes(),
            balanced_sweeps=11,
            joint_B12=(b == 12 and step.model._joint),
        )
    if preset == "p2" and name == "F0":
        old = json.loads((ROOT / "audit_rocm_pass2.json").read_text(encoding="utf-8"))
        expected = next(
            r
            for r in old["paired"]["runs"]
            if r["model"] == "F0" and r["preset"] == "fast" and r["micro_batch"] == b
        )
        n = min(20, steps)
        same = metrics[:n] == expected["metrics"][:n]
        record["previous_pass2_trajectory"] = same
        check(same, "F0 does not reproduce the archived Pass 2 trajectory")
        if steps == 20:
            check(
                weights == expected["state_sha256"] and optimizer == expected["optimizer_sha256"],
                "F0 Pass 2 final state mismatch",
            )
    return record


def observe(name, preset, b, steps, warmup):
    counters = WindowsMemory()
    cmd = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--models",
        name,
        "--presets",
        preset,
        "--micro-b",
        str(b),
        "--steps",
        str(steps),
        "--warmup",
        str(warmup),
    ]
    env = dict(
        os.environ,
        HIP_VISIBLE_DEVICES="0",
        ROCR_VISIBLE_DEVICES="0",
        KORA_CACHE_ONLY="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    peak, samples, engines, child = {}, 0, {}, None
    try:
        d0, _, prev = counters.sample()
        check(prev and d0 and max(d0.values()) < 2 * GIB, "PDH unavailable or GPU already occupied")
        start = last = time.perf_counter()
        child = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        while True:
            try:
                log = child.communicate(timeout=0.20)[0].decode("utf-8", "replace")
                break
            except subprocess.TimeoutExpired:
                dedicated, shared, current = counters.sample()
                at = time.perf_counter()
                samples += 1
                for item, amount in dedicated.items():
                    a, b0 = peak.get(item, (0, 0))
                    peak[item] = max(a, amount), max(b0, shared.get(item, 0))
                for key, value in current.items():
                    if key in prev and "engtype_Compute" in key:
                        busy = (value - prev[key]) / (1.0e5 * (at - last))
                        engines[key] = max(engines.get(key, 0.0), busy)
                prev, last = current, at
                check(at - start < 240.0, "worker timeout")
        lines = [line[7:] for line in log.splitlines() if line.startswith("RESULT ")]
        if child.returncode or len(lines) != 1:
            raise RuntimeError(log[-3500:])
        row = json.loads(lines[0])
        prefix = f"pid_{row['pid']}_"
        owned = [(k, v) for k, v in peak.items() if k.startswith(prefix)]
        check(owned, "PDH did not observe the process")
        key, (dedicated, shared) = max(owned, key=lambda it: it[1][0])
        other = max(
            (v for k, v in engines.items() if key[len(prefix) :] in k and not k.startswith(prefix)),
            default=0.0,
        )
        row["pdh"] = dict(
            peak_dedicated_mib=dedicated / 2**20,
            peak_shared_mib=shared / 2**20,
            samples=samples,
            max_other_compute_engine_percent=other,
        )
        check(shared < GIB, ("WDDM shared usage", row["pdh"]))
        return row
    finally:
        if child is not None and child.poll() is None:
            subprocess.run(
                ["taskkill.exe", "/PID", str(child.pid), "/T", "/F"],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
                check=False,
            )
            child.wait(timeout=15)
        counters.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=("F0", "Champion"), default=["F0", "Champion"])
    parser.add_argument("--presets", nargs="+", choices=("p2", "p3", "strict", "eager"), default=["p2", "p3"])
    parser.add_argument("--micro-b", type=int, choices=(6, 12), default=6)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=WORK / "paired.json")
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    arena_cache.select_cache(args)
    if args.worker:
        record = worker(args.models[0], args.presets[0], args.micro_b, args.steps, args.warmup)
        print("RESULT " + json.dumps(record, allow_nan=False), flush=True)
        return
    check(args.repeat >= 1, "at least one full repeat")
    series = dict(start_utc=now(), source=provenance(), engine_hash=engine_hash(), runs=[], completed=False)
    series["start_status"] = windows_status(series["start_utc"])
    for r in range(args.repeat):
        for j, name in enumerate(args.models[:: 1 if r % 2 == 0 else -1]):
            order = args.presets[:: 1 if (r + args.models.index(name)) % 2 == 0 else -1]
            for preset in order:
                check(provenance() == series["source"], "code changed during benchmark")
                row = observe(name, preset, args.micro_b, args.steps, args.warmup)
                row["repeat"] = r + 1
                row["status_after"] = windows_status(series["start_utc"])
                series["runs"].append(row)
                print(
                    f"{r + 1} {name} {preset} {row['tok_s']:.1f} tok/s {row['ms_step']:.3f} ms "
                    f"opt {row['opt_ms']:.3f} ms {row['allocated_gib']:.3f}/{row['reserved_gib']:.3f} GiB "
                    f"loss {row['loss_1']:.7f}->{row['loss_last']:.7f}",
                    flush=True,
                )
                print("phases", {k: round(v, 3) for k, v in row["phases"].items()}, flush=True)
                series["summary"] = summary(series["runs"])
                dump(args.out, series)
    series.update(completed=True, finish_utc=now())
    dump(args.out, series)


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
