"""Summarize paired token and wall-clock evidence from one or more verified runs."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import itertools
import zipfile
from bisect import bisect_left
from itertools import pairwise
from pathlib import Path

from v10_contract import NAMES, source_sha

IDENTITY = (
    "source_sha",
    "cache_sha256",
    "train_tokens",
    "mib",
    "batch",
    "compile",
    "validation_probe",
    "tokenizer_sha",
    "gpu",
    "torch",
)


def read_run(path):
    from run_v10_kora_v3 import validate_zip

    path = Path(path)
    if path.is_dir():
        path = path / "compact.zip"
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("archive too large")
    with zipfile.ZipFile(path) as z:
        if z.getinfo("state.json").file_size > 65536:
            raise ValueError("state too large")
        state = json.loads(z.read("state.json"))
    validate_zip(path, True, state["tag"], source_sha(Path(__file__).resolve().parent), state["models"])
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("manifest.json")), json.loads(z.read("results.json"))


def estimate(curve, axis, budget):
    """Piecewise-linear interpolation only on observed support. Keep both brackets."""
    xs = [p[axis] for p in curve]
    if not xs or not xs[0] <= budget <= xs[-1] or any(not x < y for x, y in pairwise(xs)):
        raise ValueError("no common observed budget or unordered series")
    right = bisect_left(xs, budget)
    left = right if xs[right] == budget else right - 1
    fraction = 0.0 if left == right else (budget - xs[left]) / (xs[right] - xs[left])
    lo, hi = curve[left], curve[right]
    value = (1.0 - fraction) * lo["mix_bpb"] + fraction * hi["mix_bpb"]
    return dict(
        mix_bpb=value,
        interpolated=left != right,
        lower=lo,
        upper=hi,
        last_observed_mix_bpb=lo["mix_bpb"],
    )


def summary(xs):
    if not all(math.isfinite(x) for x in xs):
        raise ValueError("nonfinite paired measurement")
    return dict(
        mean=statistics.mean(xs),
        sample_sd=statistics.stdev(xs) if len(xs) > 1 else None,
        negative_deltas=sum(x < 0 for x in xs),
        seeds=len(xs),
    )


def compare(runs, *, budget=None):
    if not runs:
        raise ValueError("need a verified paired run")
    base, first = runs[0]
    names = [name for name in NAMES if name in first]
    if len(names) < 2:
        raise ValueError("a paired comparison requires at least two models")
    seen = set()
    for meta, rows in runs:
        if set(rows) != set(names) or any(meta[k] != base[k] for k in IDENTITY):
            raise ValueError(
                "source, token budget, cache, precision, hardware, probe or model set mismatch"
            )
        if meta["seed"] in seen:
            raise ValueError("duplicate training seed")
        seen.add(meta["seed"])
        for row in rows.values():
            if row["train"]["schedule_sha"] != meta["schedule_sha"]:
                raise ValueError("unpaired document order")
    pairs = itertools.combinations(reversed(names), 2)
    out = {}
    for model, ref in pairs:
        seconds = (
            min(rows[k]["train"]["validation"][-1]["seconds"] for _, rows in runs for k in (model, ref))
            if budget is None
            else budget
        )
        details = []
        for meta, rows in runs:
            a, b = rows[model], rows[ref]
            timed = {
                k: estimate(rows[k]["train"]["validation"], "seconds", seconds) for k in (model, ref)
            }
            details.append(
                dict(
                    seed=meta["seed"],
                    order=meta["models"],
                    schedule_sha=meta["schedule_sha"],
                    throughput_ratio=a["train"]["tok_s"] / b["train"]["tok_s"],
                    full_mix_delta=a["weighted_bpb"] - b["weighted_bpb"],
                    full_code_delta=a["domains"]["code"]["bpb"] - b["domains"]["code"]["bpb"],
                    full_wiki_delta=a["domains"]["wiki"]["bpb"] - b["domains"]["wiki"]["bpb"],
                    full_rare_delta=a["rare_bpb"] - b["rare_bpb"],
                    iso_token_probe_delta=a["train"]["validation"][-1]["mix_bpb"]
                    - b["train"]["validation"][-1]["mix_bpb"],
                    iso_wall_probe_delta=timed[model]["mix_bpb"] - timed[ref]["mix_bpb"],
                    iso_wall_last_observed_delta=timed[model]["last_observed_mix_bpb"]
                    - timed[ref]["last_observed_mix_bpb"],
                    iso_wall=timed,
                )
            )
        fields = [k for k in details[0] if k.endswith("_delta")]
        out[model + "_minus_" + ref[:2]] = dict(
            tokens=base["train_tokens"],
            seconds=seconds,
            seed_deltas=details,
            throughput_ratio_mean=statistics.mean(d["throughput_ratio"] for d in details),
            across_seeds={key: summary([d[key] for d in details]) for key in fields},
        )
    speed_gate = None
    if NAMES[4] in names and NAMES[2] in names:
        ratios = [r[NAMES[4]]["train"]["tok_s"] / r[NAMES[2]]["train"]["tok_s"] for _, r in runs]
        speed_gate = dict(minimum=0.90, ratios=ratios, passed=all(v >= 0.9 for v in ratios))
    return dict(
        d4_vs_d2_speed=speed_gate,
        identity={k: base[k] for k in IDENTITY},
        seeds=sorted(seen),
        comparisons=out,
        interpretation="Lower BPB is better. Wall-clock estimates interpolate held-out probes only. "
        "Sample SD measures training-seed variation. Document intervals are separate.",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("archives", type=Path, nargs="+", help="compact.zip or its local run folder")
    p.add_argument("--seconds", type=float, help="shared wall budget inside all observed ranges")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    result = compare([read_run(path) for path in args.archives], budget=args.seconds)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="ascii") as output:
            output.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
