"""Offline checkpoint replay and an explicitly fenced last, padded update."""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
import torch

import arena_cache
import bench_rocm as be
import bench_rocm_pass3 as bench
import check_rocm_pass3 as c
import rocm_fast_pass3 as f
import train_rocm_pass3 as train
from rocm_kernels_pass3 import WORK, build_id, check, dump


def one(step, s, i, *, guarded=False):
    x, y = s.get(i, "cuda")
    if guarded:
        with c.isolated(True) as (guard, fence):
            loss, gnorm = step.run(x, y, s.x[i], i + 1, s.steps)
    else:
        loss, gnorm = step.run(x, y, s.x[i], i + 1, s.steps)
    torch.cuda.synchronize()
    valid = int(s.valid[i])
    check(math.isfinite(float(loss) + float(gnorm)) and float(gnorm) > 0.0, "invalid update")
    counts = torch.stack(list(step.last_counts.values())).cpu()
    check(counts.shape == (8, 12) and (counts.sum(-1) == valid * 2).all(), "padding counted as tokens")
    row = dict(
        step=i + 1,
        valid=valid,
        loss=float(loss),
        grad_norm=float(gnorm),
        model=be.digest_model(step.model),
        optimizer=be.digest_state(step.opt),
        counts=c.sha(counts.numpy().tobytes()),
    )
    if guarded:
        row.update(hip=guard.report, aten=fence.report)
    return row


def smoke(s, name):
    bench.qualified(name, "p3", 6)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        path = Path(tmp) / "checkpoint.pt"
        contract = dict(arm=f.MODELS[name], build=build_id(), schedule=s.sha256)
        step = f.make(name, "p3", 6)
        with step.execute():
            first = one(step, s, 0)
            train.save(path, step, contract, 1)
            second = one(step, s, 1)
        size = path.stat().st_size
        del step
        gc.collect()
        torch.cuda.synchronize()
        step = f.make(name, "p3", 6)
        i = train.load(path, step, contract)
        check(i == 1, "lost checkpoint index")
        with step.execute():
            replay = one(step, s, i)
            check(second == replay, ("checkpoint replay", second, replay))
            # Deliberately jump to the last batch. This is a tail/annealing
            # test, not a claim that the intervening updates were trained.
            last = one(step, s, s.steps - 1, guarded=True)
            check(last["valid"] < 12288, "expected a padded final batch")
        if name == "Champion":
            m = step.model
            vals = [float(v) for v in (m.anchor_buf, m.memory.drop_buf, m.pointer.drop_buf)]
            check(abs(vals[0] - 0.01) < 1.0e-7 and vals[1:] == [0.0, 0.0], "H3 final values")
            last["H3"] = vals
        print(name, "checkpoint replay exact", size, "bytes, last batch", last["valid"], flush=True)
        return dict(
            contract=contract,
            checkpoint_bytes=size,
            first=first,
            second=second,
            replay=replay,
            replay_exact=True,
            padded_update_after_two_steps=last,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(f.MODELS), choices=f.MODELS)
    parser.add_argument("--mib", type=int, choices=(64, 256), default=256)
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    arena_cache.select_cache(args)
    be.torch = torch
    s = f.schedule(args.mib)
    f.prepare_device()
    c.static()
    c.canary()
    out = dict(mib=args.mib, cache=s.cache_digest, steps=s.steps, tokens=int(s.tokens), models={})
    for name in args.models:
        out["models"][name] = smoke(s, name)
        dump(WORK / f"smoke_{args.mib}.json", out)
        gc.collect()
        torch.cuda.empty_cache()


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
