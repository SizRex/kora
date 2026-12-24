"""Summarize paired token and wall-clock evidence from one or more verified runs."""

from __future__ import annotations

import argparse
import json
import math
import statistics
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
    "dispatch",
    "precision",
    "clock",
    "optimizer",
    "validation_probe",
    "tokenizer_sha",
    "gpu",
    "torch",
)


def read_run(path):
    from run_v10_kora_moe import validate_zip

    path = Path(path)
    if path.is_dir():
        path = path / "compact.zip"
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("archive too large")
    with zipfile.ZipFile(path) as z:
        if z.getinfo("state.json").file_size > 65536:
            raise ValueError("state too large")
        state = json.loads(z.read("state.json"))
    validate_zip(
        path, True, state["tag"], source_sha(Path(__file__).resolve().parent), state["models"]
    )
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("manifest.json")), json.loads(z.read("results.json"))


def estimate(curve, axis, budget):
    """Piecewise-linear interpolation only on observed support. Keep both brackets."""
    xs = [p[axis] for p in curve]
    if (
        not xs
        or not math.isfinite(budget)
        or not xs[0] <= budget <= xs[-1]
        or any(not x < y for x, y in pairwise(xs))
    ):
        raise ValueError("no common observed budget or unordered series")
    right = bisect_left(xs, budget)
    left = right if xs[right] == budget else right - 1
    fraction = 0.0 if left == right else (budget - xs[left]) / (xs[right] - xs[left])
    lo, hi = curve[left], curve[right]
    value = (1.0 - fraction) * lo["mix_bpb"] + fraction * hi["mix_bpb"]
    if not math.isfinite(value):
        raise ValueError("nonfinite probe score")
    return dict(
        mix_bpb=value,
        estimated_targets=(
            (1.0 - fraction) * lo["tokens"] + fraction * hi["tokens"]
            if "tokens" in lo and "tokens" in hi
            else None
        ),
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


def compare(runs, *, budget=None, cu_per_hour=None):
    if not runs:
        raise ValueError("need a verified paired run")
    base, first = runs[0]
    names = [name for name in NAMES if name in first]
    if len(names) < 2:
        raise ValueError("at least two matched contenders are required")
    if cu_per_hour is not None and (not math.isfinite(cu_per_hour) or cu_per_hour <= 0):
        raise ValueError("the assigned hourly CU rate must be positive")
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise ValueError("invalid common time")
    observed_backend = {k: first[k]["train"]["dispatch"]["path"] for k in names}
    seen = set()
    synthetic = bool(first[names[0]].get("synthetic"))
    for meta, rows in runs:
        if set(rows) != set(names) or any(meta[k] != base[k] for k in IDENTITY):
            raise ValueError(
                "source, token budget, cache, precision, hardware, probe or model set mismatch"
            )
        if meta["seed"] in seen:
            raise ValueError("duplicate training seed")
        seen.add(meta["seed"])
        if set(meta["models"]) != set(names) or len(meta["models"]) != len(names):
            raise ValueError("manifest order does not describe the measured arms")
        for arm, row in rows.items():
            train = row["train"]
            if (
                bool(row.get("synthetic")) != synthetic
                or train["tokens"] != meta["train_tokens"]
                or train["validation"][-1]["tokens"] != meta["train_tokens"]
                or train["dispatch"]["path"] != observed_backend[arm]
                or train["moe_health"]["dropped"] != 0
            ):
                raise ValueError("unmatched backend, exposure or dropped assignments")
            if row["train"]["schedule_sha"] != meta["schedule_sha"]:
                raise ValueError("unpaired document order")
    # Keep the sparse candidate first for both dense controls.
    pairs = [
        (NAMES[i], NAMES[j])
        for i, j in ((1, 0), (2, 0), (3, 0), (1, 3), (2, 3), (2, 1))
        if NAMES[i] in names and NAMES[j] in names
    ]
    out = {}
    for model, ref in pairs:
        seconds = (
            min(
                rows[k]["train"]["validation"][-1]["seconds"]
                for _, rows in runs
                for k in (model, ref)
            )
            if budget is None
            else budget
        )
        details = []
        for meta, rows in runs:
            a, b = rows[model], rows[ref]
            timed = {
                k: estimate(rows[k]["train"]["validation"], "seconds", seconds)
                for k in (model, ref)
            }
            details.append(
                dict(
                    seed=meta["seed"],
                    order=meta["models"],
                    schedule_sha=meta["schedule_sha"],
                    full_mix_delta=a["weighted_bpb"] - b["weighted_bpb"],
                    full_code_delta=a["domains"]["code"]["bpb"] - b["domains"]["code"]["bpb"],
                    full_wiki_delta=a["domains"]["wiki"]["bpb"] - b["domains"]["wiki"]["bpb"],
                    full_rare_delta=a["rare_bpb"] - b["rare_bpb"],
                    full_wiki_rare_delta=a["domains"]["wiki"]["rare_bpb"]
                    - b["domains"]["wiki"]["rare_bpb"],
                    wall_seconds={k: rows[k]["train"]["seconds"] for k in (model, ref)},
                    execution={
                        k: dict(
                            path=rows[k]["train"]["dispatch"]["path"],
                            layout=rows[k]["train"]["dispatch"]["layout"],
                            retries=rows[k]["train"]["moe_health"]["retries"],
                            padding_fraction=rows[k]["train"]["moe_health"].get(
                                "padding_fraction", 0.0
                            ),
                        )
                        for k in (model, ref)
                    },
                    steady_tokens_per_second={k: rows[k]["train"]["tok_s"] for k in (model, ref)},
                    cu_per_billion_targets=(
                        {
                            k: rows[k]["train"]["seconds"]
                            * cu_per_hour
                            / 3600
                            * 1e9
                            / meta["train_tokens"]
                            for k in (model, ref)
                        }
                        if cu_per_hour
                        else None
                    ),
                    review_required=any(
                        rows[k]["train"]["moe_health"].get("review_required", False)
                        for k in (model, ref)
                    ),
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
            common_cu=seconds * cu_per_hour / 3600 if cu_per_hour else None,
            replicated_both_axes=(
                not synthetic
                and len(details) >= 2
                and all(
                    d["full_mix_delta"] < 0
                    and d["iso_wall_probe_delta"] < 0
                    and not d["review_required"]
                    for d in details
                )
            ),
            seed_deltas=details,
            across_seeds={key: summary([d[key] for d in details]) for key in fields},
        )
    return dict(
        identity={k: base[k] for k in IDENTITY},
        synthetic=synthetic,
        seeds=sorted(seen),
        comparisons=out,
        backend=observed_backend,
        cu_per_hour=cu_per_hour,
        interpretation="Lower BPB is better. Wall-clock estimates interpolate held-out probes only. "
        "Sample SD measures training-seed variation. Document intervals are separate.",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("archives", type=Path, nargs="+", help="compact.zip or its local run folder")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--seconds", type=float, help="shared wall budget inside all observed ranges"
    )
    group.add_argument("--cu", type=float, help="shared CU budget at the supplied fixed rate")
    p.add_argument("--cu-per-hour", type=float, help="actual common billing rate for CU conversion")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    if args.cu is not None and (args.cu_per_hour is None or args.cu_per_hour <= 0):
        p.error("--cu requires a positive --cu-per-hour")
    seconds = args.seconds if args.cu is None else 3600 * args.cu / args.cu_per_hour
    result = compare(
        [read_run(path) for path in args.archives], budget=seconds, cu_per_hour=args.cu_per_hour
    )
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="ascii") as output:
            output.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
