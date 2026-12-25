"""Follow-up to the primary Champion comparison. Four more preselected seeds."""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import traceback

sys.dont_write_bytecode = True
import torch

import arena_cache
import bench_rocm_pass3 as be
import check_rocm_pass3 as tests
import quality_pass3 as quality
import rocm_fast_pass3 as f
from rocm_kernels_pass3 import WORK, check, dump, engine_hash
from status_pass3 import windows_status

SEEDS = (4830, 4831, 4832, 4833)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=f.MODELS, default="Champion")
    parser.add_argument("--resume", action="store_true")
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    arena_cache.select_cache(args)
    name = args.model
    primary = json.loads((WORK / f"quality_{name}.json").read_text(encoding="utf-8"))
    check(primary["engine_hash"] == engine_hash() and primary["runs"]["p2"]["steps"] == 200, "stale primary")
    start = be.now()
    s = f.schedule()
    heldout = quality.data(s)
    f.prepare_device()
    tests.static()
    tests.canary()
    path = WORK / f"stability_{name}.json"
    out = dict(
        engine_hash=engine_hash(),
        schedule=s.sha256,
        start=start,
        seeds=[f.SEED, *SEEDS],
        comparisons={str(f.SEED): primary["p3_minus_p2"]},
        primary=f.SEED,
        runs={},
    )
    if args.resume and path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        check(old["engine_hash"] == out["engine_hash"] and old["seeds"] == out["seeds"], "stale extra runs")
        out = old
    dump(path, out)
    for i, seed in enumerate(SEEDS):
        pair = out["runs"].setdefault(str(seed), {})
        for preset in ("p3", "p2") if i % 2 == 0 else ("p2", "p3"):
            if preset in pair:
                continue
            check(engine_hash() == out["engine_hash"], "changed engine")
            gc.collect()
            torch.cuda.empty_cache()
            print("seed", seed, preset, flush=True)
            model, run = quality.fit(s, name, preset, 200, init_seed=seed)
            gc.collect()
            run["heldout"] = quality.evaluate(model, *heldout)
            run["windows"] = windows_status(start)
            del model
            pair[preset] = run
            print(seed, preset, run["heldout"]["mix"], flush=True)
            dump(path, out)
        a, b = pair["p2"], pair["p3"]
        check(all(a[k] == b[k] for k in ("initial_model", "initial_rng", "final_rng")), "unpaired seeds")
        comparison = quality.paired(a["heldout"], b["heldout"])
        out["comparisons"][str(seed)] = comparison
        print("P3 minus P2", seed, comparison, flush=True)
        dump(path, out)
    deltas = [float(out["comparisons"][str(i)]["delta"]) for i in out["seeds"]]
    out.update(
        mean=statistics.mean(deltas),
        median=statistics.median(deltas),
        lower_bpb_count=sum(d < 0 for d in deltas),
        higher_bpb_count=sum(d > 0 for d in deltas),
        finish=be.now(),
        complete=True,
    )
    dump(path, out)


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
