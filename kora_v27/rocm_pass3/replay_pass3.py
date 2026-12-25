"""Separate free-trajectory drift from local errors at step 20.

Restore the P3 state before update 20 into both trainers. Also compare
the two pointer + CE implementations on the *same* hidden state and
dropout draws, without recomputing the trunk in the eager comparator.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import traceback

sys.dont_write_bytecode = True
import torch

import arena_cache
import attention_pass3 as att
import check_rocm_pass3 as c
import rocm_copy_pass3 as cp
import rocm_fast_pass3 as f
import verify_pass3 as verify
from rocm_kernels_pass3 import WORK, check, dump, engine_hash


def head(m, h, x, y, draw, fast):
    h = h.detach().requires_grad_()
    a, b = f.core.history_ids(x, None)
    rel, mask = f.core.masks(x, None, None)
    y = y.masked_fill(y == 16384, -100)
    w = m.emb.weight[:16384]
    anchor = m.anchor_buf if hasattr(m, "anchor_buf") else h.new_tensor(m.anchor)
    names = dict(h=h, tied=w, **dict(m.pointer.named_parameters()))
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        if fast:
            ptr = cp.pointer(m.pointer, h, x, a, b, rel, y, draw)
            loss, _ = cp.linear_ce(h, w, y, ptr, anchor, m.c.z_loss)
        else:
            ptr = m.pointer(h, x, a, b, mask, None, draw)
            mix, base, z = f.core.likelihood(h, w, y, ptr, 1024, z_loss=m.c.z_loss)
            n = (y >= 0).sum().clamp_min(1)
            loss = (mix + z).sum() / n + anchor * (base.sum() / n)
    torch.cuda.synchronize()
    grads = torch.autograd.grad(loss * 0.5, list(names.values()))
    torch.cuda.synchronize()
    return (
        float(loss.detach()),
        c.cpu_snapshot(zip(names, grads)),
        c.cpu_snapshot([(k, ptr[k]) for k in ("pre_gate", "target_mass", "lam", "lift")]),
    )


def signed_cosine(actual, reference):
    u = v = w = 0.0
    by_param = {}
    for name, value in actual.items():
        dot = aa = bb = 0.0
        for a, b in zip(
            value.reshape(-1).split(1 << 20), reference[name].reshape(-1).split(1 << 20), strict=True
        ):
            a, b = a.double(), b.double()
            dot += float(a @ b)
            aa += float(a @ a)
            bb += float(b @ b)
        u += dot
        v += aa
        w += bb
        by_param[name] = dict(dot=dot, test_l2=math.sqrt(aa), reference_l2=math.sqrt(bb))
    return dict(
        cosine=u / math.sqrt(v * w),
        dot=u,
        test_l2=math.sqrt(v),
        reference_l2=math.sqrt(w),
        per_param=by_param,
    )


def run(s, name):
    report = dict(name=name, engine_hash=engine_hash(), step=20)
    existing = json.loads((WORK / f"trajectory_{name}.json").read_text(encoding="utf-8"))
    row, snap, ckpt = verify.trajectory(s, name, "p3", take_checkpoint=True)
    check(
        existing["p3"]["steps"] == row["steps"]
        and all(v == existing["p3"]["snapshots"]["20"][k] for k, v in row["snapshots"]["20"].items()),
        "replay did not reproduce P3",
    )
    del snap[1]
    eager, eager_snap, _ = verify.trajectory(s, name, "eager", restore=ckpt)
    d = c.compare(snap[20], eager_snap[20], detail=True)
    cosine = signed_cosine(snap[20]["grad"], eager_snap[20]["grad"])
    report.update(
        p3_state_step20=d, fp64=cosine, p3=row["steps"][-1], eager=eager["steps"][-1], reproduced_p3=True
    )
    print(name, "same P3 state", d["loss_abs"], d["grad"]["max_diff"], cosine["cosine"], flush=True)
    check(d["loss_abs"] < 0.01 and cosine["cosine"] > 0.99, "reverse replay mismatch")
    del eager_snap, snap
    gc.collect()
    torch.cuda.empty_cache()
    step = f.make(name, "p3", 6)
    step.model.load_state_dict(ckpt["model"])
    ref, _ = f.model_and_optimizer(name, "cuda")
    ref.load_state_dict(ckpt["model"])
    torch.cuda.set_rng_state(ckpt["rng"])
    draws = [(torch.rand(6, 1, 1, device="cuda"), torch.rand(6, 1024, device="cuda")) for _ in range(2)]
    del ckpt
    x, y = s.get(19, "cuda")
    rows = []
    with c.isolated(True) as (guard, fence):
        for j, draw in enumerate(draws):
            a, b = x[j * 6 : (j + 1) * 6], y[j * 6 : (j + 1) * 6]
            with step.execute(), torch.autocast("cuda", dtype=torch.bfloat16):
                span = att.spans(a)
                rel = (torch.arange(a.numel(), device="cuda") - span[:, 0]).view_as(a)
                h, info = f.bridge(step.model, a, rel, f.Packed(None, span), draw, b)
                h = h.detach()
                del info
            left, g, p = head(ref, h, a, b, draw[1], True)
            right, r, q = head(ref, h, a, b, draw[1], False)
            diff = c.metrics(g, r, detail=True)
            out = c.metrics(p, q, detail=True)
            row = dict(
                fast=left,
                eager=right,
                loss_abs=abs(left - right),
                gradient=diff,
                pointer=out,
                fast_gate_db=float(g["gate.bias"]),
                eager_gate_db=float(r["gate.bias"]),
                signed=signed_cosine(g, r),
            )
            print(
                name,
                j,
                "same hidden",
                row["loss_abs"],
                diff["cosine"],
                diff["relative_l2"],
                row["fast_gate_db"],
                row["eager_gate_db"],
                flush=True,
            )
            check(
                row["loss_abs"] < 1.0e-5 and diff["cosine"] > 0.999 and diff["relative_l2"] < 0.01,
                "head mismatch",
            )
            rows.append(row)
    report.update(head=rows, hip=guard.report, aten=fence.report)
    check(abs(sum(t["fast"] for t in rows) * 0.5 - report["p3"]["loss"]) < 1.0e-6, "wrong replay inputs")
    dump(WORK / f"replay_{name}.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(f.MODELS), choices=f.MODELS)
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    arena_cache.select_cache(args)
    s = f.schedule()
    f.prepare_device()
    c.static()
    c.canary()
    for name in args.models:
        run(s, name)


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
