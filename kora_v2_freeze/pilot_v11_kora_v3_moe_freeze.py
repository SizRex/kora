"""Kora v3-MoE Freeze Arena. Corpus access and real training require the assigned /content GPU."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
import statistics
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import torch

import v11_data as data
from v11_contract import (
    EXPERTS,
    REPORTS,
    TOP_K,
    arena_options,
    check_arena,
    checked_tag,
    pilot_argv,
    source_sha,
)
from v11_core import BOS, configure_attention, masks
from v11_costs import cost_row, write_csv
from v11_dispatch import select_dispatch, tile_geometry
from v11_eval import (
    ValidationProbe,
    amp,
    benchmark,
    bootstrap,
    build_tasks,
    draft_probe,
    natural,
    overwrite_docs,
)
from v11_health import Health
from v11_models import Config, Model
from v11_moe import routing_stats
from v11_optim import ADAM_PEAK, MUON_PEAK, optimizer, describe
from v11_plots import plot
from v11_timing import no_mtp_report


def schedule_factor(step, steps):
    """The one-based arena warmup and cosine decay to 10%."""
    warm = max(1, min(steps // 3, max(50, round(0.03 * steps))))
    return min(1.0, step / warm) * (
        0.55 + 0.45 * math.cos(math.pi * max(0, step - warm) / max(1, steps - warm))
    )


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def training_graph(model):
    """The candidate graph never mutates balance state, optimizer state or persistent KV."""

    def step_graph(x, y, prepared, draws=None):
        objective, info = model.objective(x, y, prepared=prepared, trial=True, draws=draws)
        slots = {key: reader["slots"] for key, reader in info["semantic"].items()}
        valid = (y >= 0) & (y != BOS)
        ptr = info["pointer"]
        auxiliary = torch.stack(
            ((ptr["lam"].detach() * valid).sum(), ((ptr["target_mass"] > 0) & valid).sum())
        )
        # Keep the five-column summary stable. An absent draft is serialized as null.
        parts = info["loss_parts"]
        if not model.k:
            parts = torch.cat((parts, parts.new_zeros(1)))
        s = torch.cat(
            (parts * valid.sum(), auxiliary, info["draft_losses"] * valid.sum())
        )
        return objective, slots, s, routing_stats(info["moe"], valid)

    return step_graph


def attempt(model, run_step, x, y, prepared, plan):
    """A failed capacity trial is discarded before backward. Retry every token.

    Draw both dropout masks outside either implementation so eager replay sees
    exactly the same masks as compiled training. Restore the generator snapshot
    as well. The graph contains no semantic or router updates.
    """
    dev = x.device
    draws = (torch.rand(len(x), 1, 1, device=dev), torch.rand(x.shape, device=dev))
    check = (
        plan["path"] == "padded" and plan["capacity"] is not None and plan["capacity"] < x.numel()
    )
    if check:
        cpu_state = torch.random.get_rng_state()
        device_state = torch.cuda.get_rng_state(dev) if x.is_cuda else None
    result = run_step(x, y, prepared, draws)
    if not check or not bool(result[3][:, EXPERTS].any()):
        return result, 0, 0
    work = int(result[3][:, EXPERTS + 1].sum())
    del result
    torch.random.set_rng_state(cpu_state)
    if x.is_cuda:
        torch.cuda.set_rng_state(device_state, dev)
    # Exact eager linears avoid a second full compile for a single bad batch.
    model.configure_dispatch("exact")
    try:
        retry = training_graph(model)(x, y, prepared, draws)
    finally:
        model.configure_dispatch("padded", plan["capacity"])
    if bool(retry[3][:, EXPERTS].any()):
        raise RuntimeError("an exact replay must never overflow")
    return retry, 1, work


def update(model, opt, loss, slots, y, dev, routes, meter=None):
    """Commit controller statistics once, after all optimizers have succeeded."""
    valid = (y >= 0) & (y != BOS)
    if not bool(valid.any()):
        return loss.detach().new_zeros(())
    if len(model.sites):
        counts = routes[:, :EXPERTS].sum(1)
        if len(routes) != len(model.sites) or not bool(
            (counts == valid.sum() * TOP_K).all()
            & (routes[:, EXPERTS] == 0).all()
            & torch.isfinite(routes).all()
        ):
            raise RuntimeError("invalid or uncommitted routing transaction")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not bool(torch.isfinite(grad_norm) & torch.isfinite(loss.detach())):
        raise FloatingPointError("nonfinite update")
    if meter is not None:
        if dev.type == "cuda":
            meter.extend(
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            )
            meter[0].record()
        else:
            meter.append(time.perf_counter())
    opt.step()
    if meter is not None:
        if dev.type == "cuda":
            meter[1].record()
        else:
            meter.append(time.perf_counter())
    model.commit_counts(slots, valid, routes)
    return grad_norm


def timing_windows(history, warmup):
    """Report only complete 100-update windows. Short CPU fixtures have none."""
    windows = []
    for first in range(warmup, min(len(history), warmup + 300), 100):
        points = history[first : first + 100]
        if len(points) < 100:
            break
        prev = history[first - 1] if first else dict(tokens=0, train_seconds=0.0)
        durations = [
            pt["train_seconds"] - before["train_seconds"]
            for before, pt in zip([prev, *points[:-1]], points, strict=True)
        ]
        elapsed = sum(durations)
        tokens = points[-1]["tokens"] - prev["tokens"]
        windows.append(
            dict(
                first=first + 1,
                last=first + 100,
                seconds=elapsed,
                p50_ms=1000 * statistics.median(durations),
                p95_ms=1000 * sorted(durations)[94],
                optimizer_fraction=sum(p["optimizer_seconds"] for p in points) / elapsed,
                retries=sum(p["retries"] for p in points),
                valid_targets=tokens,
                tok_s=tokens / elapsed,
            )
        )
    return windows


def train(
    model, schedule, dev, compile_model, progress=None, log_every=200, probe=None, dispatch="auto"
):
    """Synchronize each wall sample. Setup, compilation, retries and probes are billable."""
    model.train()
    sync(dev)
    start = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    bs, context = schedule.x.shape[1:]
    plan = select_dispatch(model, dev, bs * context, request=dispatch, compile_model=compile_model)
    plan.update(initial_capacity=plan["capacity"], capacity_changes=[], replay_path="exact")
    plan["layout"] = "per_expert" if plan["path"] == "padded" else plan["path"]
    backend = configure_attention(model, "flex" if compile_model else "sdpa", batch=bs)
    if compile_model and backend["attn"] != "flex":
        raise RuntimeError(f"requested FlexAttention unavailable: {backend['fallback']}")
    opt = optimizer(model, dev)
    stats = torch.zeros(5 + model.k, device=dev, dtype=torch.float64)
    hits = {
        key: torch.zeros(model.c.sem_heads, model.c.sem_side**2, dtype=torch.int64, device=dev)
        for key in model.semantic
    }
    records, validation = [], []
    step_graph = training_graph(model)
    run_step = (
        torch.compile(step_graph, fullgraph=True, dynamic=False) if compile_model else step_graph
    )
    steps, tokens = schedule.steps, 0
    warmup = min(20, steps // 4)
    health = Health(model, warmup)
    eval_at = {round(i * steps / 20) for i in range(21)}
    active = eval_seconds = warm_seconds = 0.0
    warm_tokens = 0
    last_retry = -100
    sync(dev)
    setup_seconds = time.perf_counter() - start

    def observe(step):
        nonlocal eval_seconds
        if probe is None or step not in eval_at:
            return
        before = time.perf_counter()
        values = probe(model, route_observer=health.probe)
        sync(dev)
        now = time.perf_counter()
        eval_seconds += now - before
        validation.append(
            dict(step=step, tokens=tokens, seconds=now - start, train_seconds=active, **values)
        )

    observe(0)
    for i in range(steps):
        before = time.perf_counter()
        x, y = schedule.get(i, dev)
        prepared = masks(x, None, None, model.pack_documents)
        opt.zero_grad(set_to_none=True)
        fraction = schedule_factor(i + 1, steps)
        for group in opt.param_groups:
            group["lr"] = fraction * ADAM_PEAK * group["mult"]
        with amp(dev):
            result, retries, discarded = attempt(model, run_step, x, y, prepared, plan)
        loss, slots, counters, routes = result
        del result
        meter = [] if warmup <= i < warmup + 300 else None
        grad_norm = update(model, opt, loss, slots, y, dev, routes, meter)
        valid = (y >= 0) & (y != BOS)
        stats += counters
        for key, idx in slots.items():
            dest = hits[key]
            ids = idx.permute(2, 0, 1, 3).reshape(model.c.sem_heads, -1)
            freq = valid.flatten().long().repeat_interleave(idx.size(-1))[None].expand_as(ids)
            dest.scatter_add_(1, ids, freq)
        count = int(schedule.valid[i])
        if count <= 0 or count != int(valid.sum()):
            raise RuntimeError("invalid target coverage")
        tokens += count
        health.record(routes, count, x.numel(), retries, discarded)
        if retries:
            # One extra specialization bounds steady-state padding even when
            # every token selects the same pair for the rest of the run.
            if i - last_retry <= 32:
                tiles, height = tile_geometry(TOP_K * x.numel())
                plan["capacity"] = None
                plan["layout"] = "tiled"
                plan["capacity_changes"].append(
                    dict(after_step=i + 1, layout="tiled", tiles=tiles, rows_per_tile=height)
                )
                model.configure_dispatch("tiled")
            last_retry = i
        sync(dev)
        now = time.perf_counter()
        active += now - before
        if i + 1 == warmup:
            warm_seconds, warm_tokens = active, tokens
        record = dict(
            step=i + 1,
            steps=steps,
            tokens=tokens,
            objective=float(loss.detach()),
            main=float(counters[0]) / count,
            gradient_norm=float(grad_norm),
            seconds=now - start,
            train_seconds=active,
            retries=retries,
        )
        if meter is not None:
            record["optimizer_seconds"] = (
                meter[0].elapsed_time(meter[1]) / 1000 if x.is_cuda else meter[1] - meter[0]
            )
        records.append(record)
        del loss, slots, counters, routes, prepared
        observe(i + 1)
        if progress and (i == 0 or (i + 1) % log_every == 0 or i + 1 == steps):
            progress(
                dict(
                    record,
                    dispatch=plan["path"],
                    layout=plan["layout"],
                    total_retries=health.retries,
                    peak_load=health.peak,
                    capacity=plan["capacity"],
                )
            )
    sync(dev)
    elapsed = time.perf_counter() - start
    if tokens != schedule.tokens:
        raise AssertionError("training token coverage")
    opt.zero_grad(set_to_none=True)
    total_hits = torch.stack(list(hits.values())).sum(0)
    p = total_hits.double() / total_hits.sum(-1, keepdim=True).clamp_min(1)
    effective = (-(p * p.clamp_min(1e-30).log()).sum(-1)).exp().tolist()
    dead = {k: float((v == 0).float().mean()) for k, v in {**hits, "union": total_hits}.items()}
    report = health.report(model)
    # Batch-one decoding is always exact. Avoid holding a training-size bucket
    # during the independent evaluation on small variable-length prefixes.
    if plan["path"] == "padded":
        model.configure_dispatch("exact")
    plan["evaluation"] = "exact" if plan["path"] == "padded" else plan["path"]
    components = (stats[:5] / tokens).tolist()
    if not model.k:
        components[2] = None
    return dict(
        tokens=tokens,
        steps=steps,
        warmup_steps=warmup,
        seconds=elapsed,
        train_seconds=active,
        setup_seconds=setup_seconds,
        probe_seconds=eval_seconds,
        tok_s=(tokens - warm_tokens) / max(1e-9, active - warm_seconds),
        all_tok_s=tokens / max(1e-9, elapsed),
        peak_vram_bytes=torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else 0,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(dev) if dev.type == "cuda" else 0,
        attention=backend,
        compiled=compile_model,
        history=records,
        validation=validation,
        timing_windows=timing_windows(records, warmup),
        first_update_seconds=records[0]["train_seconds"],
        dispatch=plan,
        moe_health=report,
        schedule_sha=schedule.sha256,
        optimizer=describe(model),
        main_anchor_mtp_gate_hit=components,
        draft_loss_by_depth=(stats[5:] / tokens).tolist(),
        semantic_dead=dead,
        effective_slots=effective,
    )


class Reports:
    """Publish each measured prefix only after the new ZIP passes a CRC check."""

    def __init__(self, work, tag, sha, names):
        self.work, self.tag, self.sha, self.names = work, tag, sha, names
        self.start = time.monotonic()
        self.completed = []

    def emit(self, stage, *, status="running", **detail):
        completed = list(self.completed)
        if stage == "measured":
            if detail["model"] != self.names[len(completed)]:
                raise ValueError("out-of-order contender")
            completed.append(detail["model"])
        final = status == "complete"
        if final and completed != self.names:
            raise ValueError("unmeasured contenders")
        state = dict(
            tag=self.tag,
            status=status,
            stage=stage,
            source_sha=self.sha,
            models=self.names,
            seconds=round(time.monotonic() - self.start, 3),
            completed=completed,
            detail=detail,
        )
        if status == "error":
            state["error"] = detail.get("error", stage)
        if final or stage == "measured" or not (self.work / "progress.zip").is_file():
            dest = self.work / ("compact.zip" if final else "progress.zip")
            tmp = dest.with_suffix(".part.zip")
            try:
                with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
                    z.writestr("state.json", json.dumps(state, allow_nan=False).encode())
                    for name in REPORTS[1:]:
                        path = self.work / name
                        if final or path.is_file():
                            z.write(path, name)
                with zipfile.ZipFile(tmp) as z:
                    if z.testzip():
                        raise ValueError("archive CRC")
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
        self.completed = completed
        data.save(self.work / "state.json", state)
        data.log(stage, detail)


def run(a, work, reports):
    data.cloud(work)
    hardware = torch.cuda.get_device_name()
    if (
        "RTX PRO 6000" not in hardware.upper()
        or "BLACKWELL" not in hardware.upper()
        or torch.cuda.get_device_capability() != (12, 0)
    ):
        raise RuntimeError("an assigned G4 RTX PRO 6000 Blackwell runtime is required")
    data.LOG_PATH = work / "gpu.log"
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    reports.emit("data", mib=a.mib)
    tok, train_ids, val, bench, meta = data.obtain_data(work, a.mib, a.reuse_data_from)
    rare, _ = data.rare_set(train_ids)
    lengths = list(map(len, data.byte_table(tok)))
    tasks = build_tasks(tok, bench)
    overwrite = overwrite_docs(tok)
    probe = ValidationProbe(val, lengths, dev)
    schedule = data.PackedSchedule(train_ids, a.batch, seed=a.seed)
    if schedule.tokens != meta["train_tokens"]:
        raise ValueError("manifest token count")
    del bench, train_ids
    meta.update(
        run_id=a.run_id,
        models=a.models,
        config=asdict(Config()),
        source_sha=reports.sha,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        seed=a.seed,
        batch=a.batch,
        compile=a.compile,
        dispatch=a.dispatch,
        validation_probe=probe.identity,
        clock="synchronized wall from preflight through fixed validation, before full evaluation",
        schedule_sha=schedule.sha256,
        steps=schedule.steps,
        bootstrap_draws=data.DRAWS,
        precision="BF16 autocast, FP32 master parameters and router logits",
        packages={
            name: importlib.metadata.version(name) for name in ("tokenizers", "numpy", "matplotlib")
        },
        optimizer=dict(
            name="M1 Muon or head-wise and per-expert NorMuon + CWD + balanced Nesterov",
            adam_peak=ADAM_PEAK,
            muon_peak=MUON_PEAK,
            clip=1.0,
            schedule="v5 warmup and cosine",
        ),
    )
    data.save(work / "manifest.json", meta)
    results, costs = {}, []
    for name in a.models:
        torch.manual_seed(a.seed)
        m = Model(name).to(dev)
        cost = cost_row(m)
        reports.emit("training", model=name, steps=schedule.steps, mode=m.sem_mode)
        history = train(
            m,
            schedule,
            dev,
            a.compile,
            lambda record, name=name: reports.emit("training", model=name, **record),
            probe=probe,
            dispatch=a.dispatch,
        )
        reports.emit(
            "evaluation",
            model=name,
            tok_s=history["tok_s"],
            dispatch=history["dispatch"]["path"],
            retries=history["moe_health"]["retries"],
            review_required=history["moe_health"].get("review_required", False),
        )
        metrics = natural(m, val, rare, lengths, dev, a.batch, overwrite=overwrite)
        scores = {}
        for key, items in tasks.items():
            reports.emit("benchmark", model=name, task=key)
            scores[key] = benchmark(m, key, items, dev, bs=a.batch)
        reports.emit("draft", model=name, k=m.k)
        diagnostics = draft_probe(m, val, dev, a.batch)
        metrics.update(cost=cost, train=history, benchmarks=scores, draft=diagnostics)
        metrics["peak_vram_bytes"] = torch.cuda.max_memory_allocated(dev)
        results[name] = metrics
        costs.append(cost)
        write_csv(work / "costs.csv", costs)
        data.save(work / "results.json", results)
        ci = bootstrap(results)
        data.save(work / "bootstrap.json", ci)
        data.save(work / "wall_clock.json", no_mtp_report(results))
        reports.emit("measured", model=name, mix_bpb=metrics["weighted_bpb"])
        del m
        if a.compile:
            torch.compiler.reset()
        gc.collect()
        torch.cuda.empty_cache()
    plot(work, results, ci)
    reports.emit("finished", status="complete")


def options(argv=None):
    p = arena_options(argparse.ArgumentParser(description=__doc__, allow_abbrev=False))
    p.add_argument("--run-id", type=checked_tag, required=True)
    return check_arena(p.parse_args(argv))


def main(argv=None):
    a = options(argv)
    work = Path("/content") / ("v11_" + a.run_id)
    data.cloud(work)
    if Path(__file__).resolve().parent != work:
        raise ValueError("pilot must run from its verified package")
    if any((work / name).exists() for name in ("gpu.log", "manifest.json", "compact.zip")):
        raise FileExistsError("refusing to overwrite an existing run")
    sha = source_sha(work)
    opts = json.loads((work / "run.json").read_text(encoding="utf8"))
    if (
        opts["source_sha"] != sha
        or opts["models"] != a.models
        or opts["tag"] != a.run_id
        or opts["argv"] != pilot_argv(a, a.run_id)
    ):
        raise ValueError("run identity mismatch")
    reports = Reports(work, a.run_id, sha, a.models)
    try:
        run(a, work, reports)
    except BaseException as exc:
        reports.emit("failed", status="error", error=f"{type(exc).__name__}: {str(exc)[:380]}")
        raise


if __name__ == "__main__":
    main()
