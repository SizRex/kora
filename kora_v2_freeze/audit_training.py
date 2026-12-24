"""Two real full-size CPU training runs per arm. Uses only synthetic documents."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import tempfile
import time
from pathlib import Path

from check_v11_cpu import BLOCKED, ROOT, environment
from v11_contract import NAMES, PAYLOAD, digest

TILED_STEPS, GROUPED_STEPS = 48, 12
SOURCES = (*(p for p in PAYLOAD if p != "v11_plots.py"), "audit_models.py",
           "audit_protocol.py", "audit_training.py", "v11_compare.py")
FILES = ("results.json", "grouped.json", "replication.json", "wall_clock.json", "bootstrap.json")


def identity():
    h = hashlib.sha256()
    for path in SOURCES:
        h.update(path.encode())
        h.update(bytes.fromhex(digest(ROOT / path)))
    return h.hexdigest()


def validate(train, path, steps):
    import math

    assert train["batch"] == 1 and train["context"] == 1024 and train["steps"] == steps
    assert train["dispatch"]["path"] == path and train["tokens"] == steps * 1024
    assert train["moe_health"]["dropped"] == 0
    assert train["moe_health"]["valid_assignments"] == steps * 1024 * 16
    assert len(train["history"]) == steps and len(train["optimizer_gradients"]) == steps
    assert all(0 < step["gradient_norm"] < math.inf and 0 < step["objective"] < math.inf
               for step in train["history"])
    assert train["tensors_with_nonzero_grad"] == train["trainable_tensors"]
    assert train["all_parameters_finite"] and sum(train["measured_moment_bytes"].values()) > 0
    assert len(train["minimum_expert_gradient_norm"]) == 16


def verify():
    dest = ROOT / "synthetic"
    evidence = json.loads((ROOT / "training.json").read_text(encoding="utf-8"))
    assert evidence["source_sha"] == identity() and evidence["status"] == "PASS"
    assert evidence["torch"] == "2.14.1+cpu" and not evidence["cuda_executed"]
    assert all(digest(dest / file) == evidence["files"][file] for file in FILES)
    tiled, grouped, replication, timing, bootstrap = [
        json.loads((dest / file).read_text(encoding="utf-8")) for file in FILES
    ]
    from v11_timing import no_mtp_report
    assert timing == no_mtp_report(tiled) and timing["applicable"]
    assert replication["synthetic"] and replication["updates"] == 12
    assert set(grouped) == set(tiled) == set(NAMES)
    for name in NAMES:
        assert tiled[name]["synthetic"] and tiled[name]["cost"]["model"] == name
        assert tiled[name]["draft"]["applicable"] is (name != NAMES[4])
        validate(tiled[name]["train"], "tiled", TILED_STEPS)
        validate(grouped[name], "cpu_grouped", GROUPED_STEPS)
        for train in (tiled[name]["train"], grouped[name]):
            assert train["trainable_tensors"] == (289 if name == NAMES[2] else 273 if name == NAMES[4] else 286)
            assert sum(train["measured_moment_bytes"].values()) == tiled[name]["cost"]["optimizer_moment_bytes"]
            assert train["sinkhorn_tensors"] == 3 * int(name != NAMES[0])
            assert bool(train["draft_loss_by_depth"]) == (name != NAMES[4])
            if name == NAMES[2]:
                fast = train["fast_control_min_abs"]
                assert set(fast) == {"fast.write", "fast.decay", "fast.gate"}
                assert all(len(values) == 4 and min(values) > 0 for values in fast.values())
    for runs in (grouped, {name: r["train"] for name, r in tiled.items()}):
        assert len({r["schedule_sha"] for r in runs.values()}) == 1
        assert len({r["probe"]["sha256"] for r in runs.values()}) == 1
    assert len(bootstrap["comparisons"]) == 10 and bootstrap["draws"] == 5000
    return evidence, tiled, grouped, replication, timing, bootstrap


def run(tmp, args):
    import torch

    if str(torch.__version__) != "2.14.1+cpu" or torch.cuda.is_initialized():
        raise RuntimeError("CPU training requires the pinned 2.14.1+cpu wheel")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")

    import audit_models as models
    import audit_protocol as protocol
    from v11_costs import cost_row
    from v11_data import save
    from v11_timing import no_mtp_report

    start = time.monotonic()
    key = identity()
    dest = ROOT / "synthetic"
    dest.mkdir(exist_ok=True)
    state = ROOT / ".training"
    state.mkdir(exist_ok=True)
    cache, *inputs = protocol.cache_checks(tmp)
    print("PASS synthetic cache and byte budgets", flush=True)
    marker = dict(source_sha=key, threads=args.threads, torch=str(torch.__version__), cache=cache)
    results, grouped, post = {}, {}, {}

    def evidence(name, callback):
        source = state / (name + ".json")
        if args.resume and source.exists():
            previous = json.loads(source.read_text(encoding="utf8"))
            if previous["marker"] == marker and previous["name"] == name:
                print("Verified source and fixture for", name, flush=True)
                return previous["evidence"]
        print("BEGIN", name, flush=True)
        record = callback()
        assert identity() == key and not BLOCKED
        save(source, dict(name=name, marker=marker, evidence=record))
        print("PASS", name, flush=True)
        gc.collect()
        return record

    def grouped_run(name):
        model = models.seeded_model(name)
        train = models.train_full(model, inputs, dispatch="cpu_grouped", steps=GROUPED_STEPS)
        validate(train, "cpu_grouped", GROUPED_STEPS)
        return train

    def tiled_run(name):
        model = models.seeded_model(name)
        cost = cost_row(model)
        train = models.train_full(model, inputs, dispatch="auto", steps=TILED_STEPS)
        validate(train, "tiled", TILED_STEPS)
        model.configure_dispatch("exact")
        checks = dict(isolation=models.isolation(model), decode=models.cache_checks(model),
                      rounded=models.rounded_cache_checks(model, trained=True))
        score = protocol.score_fixture(model, inputs, cost, train)
        return dict(checks=checks, score=score)

    for name in NAMES:
        grouped[name] = evidence(name[:2] + "_grouped", lambda: grouped_run(name))
    for name in NAMES:
        snapshot = evidence(name[:2] + "_tiled", lambda: tiled_run(name))
        results[name], post[name] = snapshot["score"], snapshot["checks"]
    paired = evidence("replication", lambda: protocol.real_replication(inputs, key))
    for filename, rows in zip(FILES, (results, grouped, paired, no_mtp_report(results),
                                       protocol.bootstrap_checks(results)), strict=True):
        save(dest / filename, rows)
    assert identity() == key and not BLOCKED and not torch.cuda.is_initialized()
    report = dict(**marker, status="PASS", cuda_executed=False, synthetic=True,
                  time_this_invocation=round(time.monotonic() - start, 3),
                  files={f: digest(dest / f) for f in FILES}, post_training=post,
                  grouped_steps_per_arm=GROUPED_STEPS, tiled_steps_per_arm=TILED_STEPS,
                  batch=1, sequence=1024, cli_calls=0, cu=0)
    save(ROOT / "training.json", report)
    verify()
    print("Verified", (GROUPED_STEPS + TILED_STEPS) * len(NAMES), "full-size updates,",
          paired["updates"], "extra paired updates", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--threads", type=int, default=5, choices=range(1, 33))
    parser.add_argument("--resume", action="store_true", help="reuse completed CPU arms with matching input hashes")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix=".train-", dir=ROOT, ignore_cleanup_errors=True) as scratch:
        environment(Path(scratch), args.threads)
        run(Path(scratch), args)
