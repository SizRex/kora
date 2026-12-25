"""Independent held-out quality check with the same evaluation model for P2 and P3.

Run only after the paired test. No validation text is used to tune a kernel.
Every training example comes from the fixed Pass 2 schedule.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import traceback

sys.dont_write_bytecode = True
import numpy as np
import torch

import arena_cache
import bench_rocm as be
import bench_rocm_pass3 as bench
import check_rocm_pass3 as c
import rocm_fast_pass3 as f
from rocm_kernels_pass3 import WORK, check, dump, engine_hash
from status_pass3 import windows_status


def data(s, cache_root=None):
    _, digest, (tok, _, validation, _, _) = f.arena_cache.generation(f.data, cache_root, s.mib)
    check(digest == s.cache_digest, "training and evaluation cache mismatch")
    lengths = np.array(list(map(len, f.data.byte_table(tok))), dtype=np.int64)
    freq = np.zeros(f.core.V, dtype=np.int64)
    for row in s.y:
        freq += np.bincount(row.reshape(-1), minlength=f.core.V + 1)[: f.core.V]
    check(int(freq.sum()) == s.tokens, "training histogram")
    rare = np.ones(f.core.V, dtype=bool)
    rare[np.argsort(-freq, kind="stable")[: round(0.2 * f.core.V)]] = False
    check(sum(map(len, validation.values())) == 399, "validation size")
    return validation, lengths, rare


def windows(docs, rare):
    """Same left neighbor and no future/past padding crossover as local_arena."""
    for i, doc in enumerate(docs):
        repeat = f.data.repeats(doc, rare)
        for start in range(0, len(doc), 1024):
            part = doc[start : start + 1024]
            n = len(part)
            x = np.full(1024, 16384, np.int64)
            y = np.full(1024, -100, np.int64)
            mask = np.zeros(1024, dtype=bool)
            if start:
                x[0] = doc[start - 1]
            x[1:n] = part[:-1]
            y[:n] = part
            mask[:n] = repeat[start : start + n]
            yield i, x, y, mask


@torch.no_grad()
def evaluate(model, validation, lengths, rare):
    model.eval()
    totals = {}
    guarded = None
    for name, docs in validation.items():
        stats = np.zeros((len(docs), 4), dtype=np.float64)
        batches = list(windows(docs, rare))
        for start in range(0, len(batches), 6):
            items = batches[start : start + 6]
            ids, xx, yy, mm = zip(*items)
            x, y = [torch.as_tensor(np.stack(a), device="cuda") for a in (xx, yy)]

            def infer(x=x, y=y):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h, info = model.features(x)
                    torch.cuda.synchronize()
                    ptr = info["pointer"]
                    base, peak = f.core.chunked_ce(h, model.emb.weight[:16384], y, chunk=512, confidence=True)
                    gate, on, _ = f.core.apply_confidence(ptr, peak)
                    mass = f.core.target_mass(ptr, y.clamp_min(0))
                    result = f.core.mix_nll(base, mass, gate, on).masked_fill(y < 0, 0.0)
                torch.cuda.synchronize()
                return result.cpu().numpy()

            if guarded is None:
                with c.isolated() as (g, fe):
                    nll = infer()
                guarded = dict(
                    hip=g.report, max_aten_wait_ms=max(q["max_wait_ms"] for q in fe.report.values())
                )
            else:
                begin = time.perf_counter()
                nll = infer()
                check(time.perf_counter() - begin < 0.5, "slow evaluation batch")
            check(np.isfinite(nll).all(), "held-out nonfinite score")
            for j, i in enumerate(ids):
                valid = yy[j] >= 0
                nb = lengths[yy[j][valid]].sum()
                rb = lengths[yy[j][mm[j]]].sum()
                stats[i] += (float(nll[j][valid].sum()), int(nb), float(nll[j][mm[j]].sum()), int(rb))
        nats, nb, rnats, rb = stats.sum(0)
        check((stats[:, 1] > 0).all() and rb > 0.0 and (stats[:, 3] <= stats[:, 1]).all(), "held-out bytes")
        totals[name] = dict(
            bpb=nats / (math.log(2) * nb),
            rare_bpb=rnats / (math.log(2) * rb),
            bytes=int(nb),
            rare_bytes=int(rb),
            docs=len(docs),
            windows=len(batches),
            by_document_nats_bytes_rare=stats.tolist(),
        )
    mix = {key: sum(totals[d][key] * w / 100 for d, w in f.data.MIX.items()) for key in ("bpb", "rare_bpb")}
    return dict(mix=mix, domains=totals, first_batch_guard=guarded)


def fit(s, name, preset, count, *, init_seed=f.SEED):
    from unittest.mock import patch

    from rocm_kernels_pass3 import sha

    bench.qualified(name, preset, 6)
    # The complete data order and LR schedule are always seed 4829.
    # Only the model initialization and dropout RNG are varied in the extra pairs.
    with patch.object(f, "SEED", init_seed):
        st = f.make(name, preset, 6)
    be.torch = torch
    initial_model = be.digest_model(st.model)
    initial_rng = sha(torch.cuda.get_rng_state().numpy().tobytes())
    paired = json.loads((WORK / "paired.json").read_text(encoding="utf-8"))
    expected = next(r for r in paired["runs"] if r["model"] == name and r["preset"] == preset)
    check(paired["completed"] and paired["engine_hash"] == engine_hash(), "run final pairs first")
    records = []

    def timer(key):
        if key in ("clip", "normuon", "sinkhorn", "adamw"):
            torch.cuda.synchronize()

    st.timer = timer
    with st.execute():
        for j in range(count):
            start = time.perf_counter()
            x, y = s.get(j, "cuda")
            loss, norm = st.run(x, y, s.x[j], j + 1, s.steps)
            torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - start)
            loss, norm = float(loss), float(norm)
            check(
                math.isfinite(loss + norm)
                and norm > 0.0
                and (not records or (loss, norm) != (records[-1]["loss"], records[-1]["norm"])),
                "invalid update",
            )
            if j:
                check(ms < 500.0, "slow update")
            hist = torch.stack(list(st.last_counts.values())).cpu()
            check(hist.shape == (8, 12) and (hist.sum(-1) == 2 * s.valid[j]).all(), "missing route")
            records.append(
                dict(
                    step=j + 1,
                    loss=loss,
                    norm=norm,
                    ms=ms,
                    min_count=int(hist.min()),
                    dead=int((hist == 0).sum()),
                )
            )
            if j < 20 and init_seed == f.SEED:
                check(
                    (loss, norm)
                    == (expected["metrics"][j]["loss"], expected["metrics"][j]["grad_norm_before_clip"]),
                    ("benchmark reproduction", j + 1),
                )
            if j == 19 and init_seed == f.SEED:
                check(
                    be.digest_model(st.model) == expected["state_sha256"]
                    and be.digest_state(st.opt) == expected["optimizer_sha256"],
                    "step-20 hashes",
                )
            if (j + 1) % 50 == 0:
                print(name, preset, j + 1, "loss", round(loss, 7), "norm", round(norm, 6), flush=True)
    check(all(torch.isfinite(p).all().item() for p in st.model.parameters()), "model finite")
    check(
        all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in st.model.parameters()),
        "gradients finite",
    )
    final_rng = sha(torch.cuda.get_rng_state().numpy().tobytes())
    state = be.digest_model(st.model)
    optimizer = be.digest_state(st.opt)
    fresh, _ = f.model_and_optimizer(name, "cuda")
    fresh.load_state_dict(st.model.state_dict(), strict=True)
    f.p2.configure(fresh, f.p2.reference_options())
    check(be.digest_model(fresh) == state, "incorrect reload")
    return fresh, dict(
        step_20_match=True if init_seed == f.SEED else None,
        init_seed=init_seed,
        initial_model=initial_model,
        initial_rng=initial_rng,
        final_rng=final_rng,
        steps=count,
        model=state,
        optimizer=optimizer,
        records=records,
        min_count=min(r["min_count"] for r in records),
        max_warm_ms=max(r["ms"] for r in records[1:]),
        all_finite=True,
        assignments=int(s.valid[:count].sum()) * 16,
        dropped=0,
    )


def paired(a, b, draws=5000):
    """Stratified paired document bootstrap. The interval does not cover seed uncertainty."""
    rng = np.random.default_rng(f.SEED)
    distribution = np.zeros(draws)
    for domain, weight in f.data.MIX.items():
        x, y = (np.asarray(result["domains"][domain]["by_document_nats_bytes_rare"]) for result in (a, b))
        check(np.array_equal(x[:, 1::2], y[:, 1::2]), "unpaired examples")
        ids = rng.integers(len(x), size=(draws, len(x)))
        diff = (y[:, 0] - x[:, 0])[ids].sum(1)
        size = x[:, 1][ids].sum(1)
        distribution += (weight / 100) * diff / (math.log(2.0) * size)
    return dict(
        draws=draws,
        seed=f.SEED,
        delta=b["mix"]["bpb"] - a["mix"]["bpb"],
        ci95=np.quantile(distribution, [0.025, 0.975]).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(f.MODELS), choices=f.MODELS)
    parser.add_argument("--steps", type=int, default=200)
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    arena_cache.select_cache(args)
    check(20 <= args.steps <= 200, "20..200 complete updates")
    s = f.schedule(cache_root=args.cache_root)
    heldout = data(s, args.cache_root)
    start = bench.now()
    f.prepare_device()
    c.static()
    c.canary()
    for name in args.models:
        out = dict(start=start, model=name, schedule=s.sha256, engine_hash=engine_hash(), runs={})
        for preset in ("p2", "p3"):
            gc.collect()
            torch.cuda.empty_cache()
            model, run = fit(s, name, preset, args.steps)
            gc.collect()
            run["heldout"] = evaluate(model, *heldout)
            run["windows"] = windows_status(start)
            del model
            out["runs"][preset] = run
            print(name, preset, run["heldout"]["mix"], flush=True)
            dump(WORK / f"quality_{name}.json", out)
        out["p3_minus_p2"] = paired(*[r["heldout"] for r in out["runs"].values()])
        out["finish"] = bench.now()
        print(name, out["p3_minus_p2"], flush=True)
        dump(WORK / f"quality_{name}.json", out)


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
