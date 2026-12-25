"""Independent 20-update trajectories, shared-state VJPs and leakage tests.

No speed number is derived from these instrumented runs.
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
if "--leak" in sys.argv:
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
import torch

import arena_cache
import bench_rocm_pass3 as bench
import check_rocm_pass3 as c
import rocm_fast_pass3 as f
from rocm_kernels_pass3 import WORK, build_id, check, dump, sha


def trajectory(s, name, preset, *, ref=None, take_checkpoint=False, restore=None):
    bench.qualified(name, preset, 6)
    gc.collect()
    torch.cuda.empty_cache()
    step = f.make(name, preset, 6)
    log, snapshots = {}, {}
    checkpoint = None
    start = 1
    if restore:
        step.model.load_state_dict(restore["model"])
        step.opt.load_state_dict(restore["opt"])
        torch.cuda.set_rng_state(restore["rng"])
        start = 20
    rows = []
    with step.execute():
        for i in range(start, 21):
            x, y = s.get(i - 1, "cuda")
            if take_checkpoint and i == 20:

                def cpu(o):
                    if torch.is_tensor(o):
                        return o.detach().cpu()
                    if isinstance(o, dict):
                        return {k: cpu(v) for k, v in o.items()}
                    if isinstance(o, list):
                        return [cpu(v) for v in o]
                    return o

                checkpoint = dict(
                    model=cpu(step.model.state_dict()),
                    opt=cpu(step.opt.state_dict()),
                    rng=torch.cuda.get_rng_state(),
                )
            if i in (1, 20):
                snap = c.snapshot_update(step, x, y, s.x[i - 1], i, s.steps)
                loss, norm = snap["loss"], snap["norm"]
                log[str(i)] = {k: c.digest(snap[k]) for k in ("grad", "logits", "weights", "optimizer")}
                if ref:
                    diff = c.compare(snap, ref[i], exact=preset == "strict", detail=True)
                    log[str(i)]["vs_eager"] = diff
                    print(
                        name,
                        preset,
                        i,
                        "delta",
                        diff["loss_abs"],
                        "grad",
                        diff["grad"]["max_diff"],
                        diff["grad"]["cosine"],
                        "logits",
                        diff["logits"]["max_diff"],
                        flush=True,
                    )
                else:
                    snapshots[i] = snap
                del snap
            else:
                loss, norm = step.run(x, y, s.x[i - 1], i, s.steps)
                torch.cuda.synchronize()
                loss, norm = float(loss), float(norm)
            check(
                math.isfinite(loss + norm)
                and norm > 0.0
                and (not rows or (loss, norm) != (rows[-1]["loss"], rows[-1]["norm"])),
                "invalid step",
            )
            counts = torch.stack(list(step.last_counts.values())).cpu()
            check(counts.shape == (8, 12) and (counts.sum(-1) == 24576).all(), "dropped route")
            rows.append(
                dict(
                    step=i,
                    loss=loss,
                    norm=norm,
                    counts=sha(counts.numpy().tobytes()),
                    min_count=int(counts.min()),
                )
            )
    torch.cuda.synchronize()
    print(name, preset, "updates", len(rows), "last", rows[-1]["loss"], flush=True)
    return dict(steps=rows, snapshots=log), snapshots, checkpoint


def trajectories(s, name):
    report = dict(
        name=name,
        schedule=s.sha256,
        build_id=build_id(),
        seed=f.SEED,
        batch=12,
        micro_b=6,
        accum=2,
        t=1024,
        checkpoint_at_step=19,
        engine_hash=c.kernels.engine_hash(),
    )
    path = WORK / f"trajectory_{name}.json"
    eager, ref, ckpt = trajectory(s, name, "eager", take_checkpoint=True)
    report["eager"] = eager
    dump(path, report)
    for preset in ("strict", "p3"):
        row, _, _ = trajectory(s, name, preset, ref=ref)
        row["max_loss_delta"] = max(
            abs(a["loss"] - b["loss"]) for a, b in zip(eager["steps"], row["steps"], strict=True)
        )
        if preset == "strict":
            check(eager["steps"] == row["steps"], "strict trajectory differed")
            for key, hashes in eager["snapshots"].items():
                check(
                    all(row["snapshots"][key][k] == value for k, value in hashes.items()),
                    ("exact SHA mismatch", key),
                )
            row["all_20_loss_norm_routes_equal"] = True
            row["full_hashes_1_20_equal"] = True
        report[preset] = row
        dump(path, report)
    # This additional step starts from the same eager checkpoint, same RNG,
    # same full optimizer state and same inputs. It does not hide trajectory drift.
    row, _, _ = trajectory(s, name, "p3", ref=ref, restore=ckpt)
    report["p3_from_eager_step19"] = row
    dump(path, report)
    return report


def leakage(model, device, *, train, batch=None):
    """Test raw vocab logits AND the actual copy branch, in packed training
    with fixed dropout draws and in the regular inference API.
    """
    g = torch.Generator().manual_seed(8503)
    x = torch.randint(0, 128, (2, 64), generator=g) if batch is None else batch.clone()
    lanes, width = x.shape
    cut = width // 2
    edit = 40 if width == 64 else 768
    x[:, 0] = x[:, cut] = f.core.BOS
    x[0, 1:8] = torch.tensor([5, 2, 5, 2, 5, 7, 5])
    x[1, 36:43] = torch.tensor([4, 1, 4, 1, 4, 1, 4])
    y = torch.randint(0, 64, x.shape, generator=g)
    y[:, 1:10] = 5
    y[:, 35:45] = 4
    future = x.clone()
    future[:, edit:] = torch.randint(0, 128, (lanes, width - edit), generator=g)
    before = x.clone()
    before[:, 1:cut] = torch.randint(0, 128, (lanes, cut - 1), generator=g)
    # Move a cut in the old document and vary two cuts after the inspected prefix.
    before[1, cut // 2] = f.core.BOS
    future[0, edit + 12 : edit + 14] = f.core.BOS
    model.train(train)

    def evaluate(ids):
        a = ids.to(device)
        if train:
            with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                offsets = f.p2.document_offsets(ids.numpy(), f.core.BOS, device)
                with f.packed_attention(f.core, offsets):
                    rel, allowed = f.core.masks(a, None, None)
                    if model._native_gqa:
                        from attention_pass3 import spans

                        allowed = f.Packed(None, spans(a))
                    else:
                        allowed = f.Packed(offsets)
                    draws = (torch.ones(lanes, 1, 1, device=device), torch.ones_like(a, dtype=torch.float32))
                    h, info = f.bridge(model, a, rel, allowed, draws, y.to(device))
                    ptr = info["pointer"]
                    logits = model.head(h).float()
                    lp = logits.log_softmax(-1)
                    gate, _, lam = f.core.apply_confidence(ptr, lp.amax(-1))
                    mass = ptr["target_mass"]
                    prob = (1.0 - lam) * lp.gather(-1, y.to(device).unsqueeze(-1)).squeeze(
                        -1
                    ).exp() + lam * mass
                    out = dict(
                        logits=logits, hidden=h, gate=gate, mass=mass, prob_target=prob, lift=ptr["lift"]
                    )
                    if "pi0" in ptr:
                        out["pi0"] = ptr["pi0"]
                    for key, r in info["moe"].items():
                        out["expert_" + key] = r["ids"]
                    for key, r in info["semantic"].items():
                        out["slots_" + key] = r["slots"]
        else:
            with torch.no_grad():
                h, info = model.features(a)
                logits = model.head(h).float()
                out = dict(logits=logits, hidden=h, probabilities=f.core.full_probs(logits, info["pointer"]))
        return c.cpu_snapshot(out.items())

    reference = evaluate(x)
    results = {}
    for key, test, index in (("future", future, slice(0, edit)), ("cross_bos", before, slice(cut, width))):
        values = evaluate(test)
        check(not torch.equal(values["logits"], reference["logits"]), "ineffective leakage edit")
        errors = {
            k: float((v[:, index].float() - reference[k][:, index].float()).abs().max())
            for k, v in values.items()
        }
        check(max(errors.values()) == 0.0, ("leak", key, errors))
        results[key] = errors
    return results


def leak_test(name):
    torch.set_num_threads(1)
    print("CPU leakage", name, flush=True)
    model, opt = f.model_and_optimizer(name, "cpu")
    model.configure_dispatch("exact")
    report = {"cpu_eval": leakage(model, "cpu", train=False)}
    print("GPU leakage", name, flush=True)
    del model, opt
    gc.collect()
    step = f.make(name, "p3", 2, accum=1)
    model = step.model
    with step.execute(), c.isolated(True):
        report["gpu_train"] = leakage(model, "cuda", train=True)
        print("GPU training clean", name, flush=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            report["gpu_eval_bf16"] = leakage(model, "cuda", train=False)
        torch.use_deterministic_algorithms(True)
        try:
            report["gpu_eval_fp32_deterministic"] = leakage(model, "cuda", train=False)
        finally:
            torch.use_deterministic_algorithms(False)
    del step, model
    gc.collect()
    sample = f.schedule().get(0, "cpu")[0][:6]
    large = f.make(name, "p3", 6, accum=1)
    with large.execute(), c.isolated(True):
        report["gpu_train_B6T1024"] = leakage(large.model, "cuda", train=True, batch=sample)
    report["build_id"] = build_id()
    report["engine_hash"] = c.kernels.engine_hash()
    print(name, "future/cross-BOS CPU eval, GPU train, GPU eval: 0.0", flush=True)
    dump(WORK / f"leak_{name}.json", report)


def b12_snapshots(s, name):
    """Audit the final gradients and logits outside the throughput interval."""
    import time

    bench.qualified(name, "p3", 12)
    baseline = json.loads((WORK / f"trajectory_{name}.json").read_text(encoding="utf-8"))
    check(baseline["engine_hash"] == c.kernels.engine_hash(), "stale B6 reference")
    gc.collect()
    torch.cuda.empty_cache()
    warm = f.make(name, "p3", 6)
    with warm.execute():
        a, b = s.get(0, "cuda")
        loss, norm = warm.run(a, b, s.x[0], 1, s.steps)
        torch.cuda.synchronize()
        check(math.isfinite(float(loss) + float(norm)), "B6 runtime initialization")
    del warm, loss, norm
    gc.collect()
    out = dict(engine_hash=c.kernels.engine_hash(), model=name, schedule=s.sha256, snapshots={}, steps=[])
    step = f.make(name, "p3", 12)
    with step.execute():
        for i in range(1, 21):
            x, y = s.get(i - 1, "cuda")
            if i in (1, 20):
                snap = c.snapshot_update(step, x, y, s.x[i - 1], i, s.steps)
                loss, norm = snap["loss"], snap["norm"]
                hashes = {k: c.digest(snap[k]) for k in ("grad", "logits", "weights", "optimizer")}
                reference = baseline["p3"]["snapshots"][str(i)]
                check(
                    all(reference[k] == v for k, v in hashes.items()), ("B12 hash mismatch", name, i, hashes)
                )
                out["snapshots"][str(i)] = hashes
                del snap
            else:
                start = time.perf_counter()
                loss, norm = step.run(x, y, s.x[i - 1], i, s.steps)
                torch.cuda.synchronize()
                check(time.perf_counter() - start < 0.5, "slow B12 step")
                loss, norm = float(loss), float(norm)
            counts = torch.stack(list(step.last_counts.values())).cpu()
            row = dict(
                step=i,
                loss=loss,
                norm=norm,
                counts=sha(counts.numpy().tobytes()),
                min_count=int(counts.min()),
            )
            check(row == baseline["p3"]["steps"][i - 1], ("B12 trajectory mismatch", name, i))
            out["steps"].append(row)
    out.update(all_20_equal=True, full_hashes_1_20_equal=True)
    dump(WORK / f"joint_{name}.json", out)
    print(name, "B12/B6 full hashes equal at 1 and 20", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(f.MODELS), choices=f.MODELS)
    parser.add_argument("--leak", action="store_true")
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--b12", action="store_true")
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    arena_cache.select_cache(args)
    check(args.trajectory or args.leak or args.b12, "choose --leak, --trajectory or --b12")
    s = f.schedule()
    print(f.prepare_device())
    c.static()
    c.canary()
    for name in args.models:
        if args.leak:
            leak_test(name)
        if args.trajectory:
            trajectories(s, name)
        if args.b12:
            b12_snapshots(s, name)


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
