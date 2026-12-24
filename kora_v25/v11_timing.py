"""Direct equal-time exposures and matched-token speed. Never interpolate optimizer steps."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from itertools import pairwise

from v11_contract import NAMES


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


def completed(train, seconds):
    """Only whole, synchronized, committed updates count at the deadline."""
    history = train["history"]
    i = bisect_right([p["seconds"] for p in history], seconds)
    previous = history[i - 1] if i else dict(step=0, tokens=0, seconds=0.0)
    return dict(step=previous["step"], targets=previous["tokens"],
                at_seconds=previous["seconds"],
                next_seconds=history[i]["seconds"] if i < len(history) else None)


def measure(candidate, control, seconds=None):
    a, b = candidate["train"], control["train"]
    if (a["schedule_sha"] != b["schedule_sha"] or a["tokens"] != b["tokens"]
            or [pt["tokens"] for pt in a["history"]] != [pt["tokens"] for pt in b["history"]]
            or bool(candidate.get("synthetic")) != bool(control.get("synthetic"))):
        raise ValueError("unmatched exposure for timing")
    end = min(t["validation"][-1]["seconds"] for t in (a, b))
    seconds = end if seconds is None else seconds
    if not 0 < seconds <= end:
        raise ValueError("wall budget out of range")
    left, right = (completed(t, seconds) for t in (a, b))
    quality = None
    if seconds >= max(t["validation"][0]["seconds"] for t in (a, b)):
        x, y = (estimate(t["validation"], "seconds", seconds) for t in (a, b))
        quality = dict(probe_mix_delta=x["mix_bpb"] - y["mix_bpb"],
                       interpolation_used=x["interpolated"] or y["interpolated"],
                       last_observed_mix_delta=x["last_observed_mix_bpb"] - y["last_observed_mix_bpb"],
                       candidate=x, reference=y)
    return dict(
        schedule_sha=a["schedule_sha"],
        same_dispatch=a["dispatch"]["path"] == b["dispatch"]["path"],
        equal_tokens=dict(
            targets=a["tokens"], candidate_seconds=a["seconds"], reference_seconds=b["seconds"],
            saved_seconds=b["seconds"] - a["seconds"],
            saved_fraction=1.0 - a["seconds"] / b["seconds"],
            wall_speedup=b["seconds"] / a["seconds"],
            steady_speedup=a["tok_s"] / b["tok_s"],
            full_mix_delta=candidate["weighted_bpb"] - control["weighted_bpb"]),
        equal_wall=dict(
            seconds=seconds, candidate=left, reference=right, interpolated_targets=False,
            targets_delta=left["targets"] - right["targets"],
            completed_target_ratio=left["targets"] / right["targets"] if right["targets"] else None,
            quality_estimate=quality),
    )


def no_mtp_report(results):
    """Always emit the same JSON shape for absent, partial and reversed selections."""
    candidate, reference = NAMES[4], NAMES[1]
    result = dict(candidate=candidate, reference=reference, applicable=False)
    if candidate in results and reference in results:
        result.update(applicable=True, synthetic=bool(results[candidate].get("synthetic")),
                      **measure(results[candidate], results[reference]))
    return result
