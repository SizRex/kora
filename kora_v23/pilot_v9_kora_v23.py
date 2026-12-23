"""Kora v2.3 arena. Corpus access and real training require the assigned /content GPU."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import torch

import v9_data as data
from v9_contract import (
    REPORTS,
    arena_options,
    check_arena,
    checked_tag,
    pilot_argv,
    source_sha,
)
from v9_core import commit_readers, configure_attention, masks
from v9_costs import cost_row, write_csv
from v9_eval import (
    ValidationProbe,
    amp,
    benchmark,
    bootstrap,
    build_tasks,
    draft_probe,
    natural,
    overwrite_docs,
)
from v9_models import Config, Model
from v9_optim import ADAM_PEAK, MUON_PEAK, optimizer
from v9_plots import plot
from v9_sink import sink_preflight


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
    """The same fullgraph closure is exercised by the offline compiler checks."""

    def step_graph(x, y, prepared):
        objective, info = model(x, y, prepared=prepared)
        slots = {key: reader["slots"] for key, reader in info["semantic"].items()}
        valid = y >= 0
        ptr = info["pointer"]
        if ptr is None:
            auxiliary = torch.zeros(2, dtype=objective.dtype, device=x.device)
        else:
            auxiliary = torch.stack(
                ((ptr["lam"].detach() * valid).sum(), ((ptr["target_mass"] > 0) & valid).sum())
            )
        s = torch.cat((info["loss_parts"] * valid.sum(), auxiliary, info["draft_losses"] * valid.sum()))
        return objective, slots, s

    return step_graph


def update(model, opt, loss, slots, y, dev):
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    finite = torch.isfinite(grad_norm) & torch.isfinite(loss.detach())
    if dev.type == "cuda":
        torch._assert_async(finite, "nonfinite update")
    elif not finite:
        raise FloatingPointError("nonfinite update")
    opt.step()
    commit_readers(model.semantic, slots, y >= 0, True)
    return grad_norm


def train(model, schedule, dev, compile_model, progress=None, log_every=200, probe=None):
    """Measure actual wall time. Every step is synchronized before reading its clock.

    Wall time starts before model-specific setup and includes preflight, graph
    compilation, callbacks and fixed validation passes. Active training time
    accumulates just the step loop, excluding probes and callbacks.
    """
    model.train()
    sync(dev)
    start = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    preflight = None
    if model.has_sink and dev.type == "cuda":
        # Mandatory even for --no-compile. No degraded C1 or stop-gradient path.
        preflight = sink_preflight(dev, backend="inductor", lengths=(137, 1024), dtype=torch.bfloat16)
    bs = schedule.x.shape[1]
    backend = configure_attention(model, "flex" if compile_model else "sdpa", batch=bs)
    if compile_model and backend["attn"] != "flex":
        raise RuntimeError(f"requested FlexAttention unavailable: {backend['fallback']}")
    if model.has_sink and not compile_model:
        backend["attn"] = "dense_sink"
    opt = optimizer(model, dev)
    stats = torch.zeros(5 + model.k, device=dev, dtype=torch.float64)
    hits = {
        key: torch.zeros(model.c.sem_heads, model.c.sem_side**2, dtype=torch.int64, device=dev)
        for key in model.semantic
    }
    records, validation = [], []
    step_graph = training_graph(model)
    run_step = torch.compile(step_graph, fullgraph=True, dynamic=False) if compile_model else step_graph
    steps, tokens = schedule.steps, 0
    warmup = min(5, steps - 1)
    eval_at = {round(i * steps / 20) for i in range(21)}
    active = eval_seconds = warm_seconds = 0.0
    warm_tokens = 0
    sync(dev)
    setup_seconds = time.perf_counter() - start

    def observe(step):
        nonlocal eval_seconds
        if probe is None or step not in eval_at:
            return
        before = time.perf_counter()
        values = probe(model)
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
            loss, slots, counters = run_step(x, y, prepared)
        grad_norm = update(model, opt, loss, slots, y, dev)
        valid = y >= 0
        stats += counters
        for key, idx in slots.items():
            dest = hits[key]
            ids = idx.permute(2, 0, 1, 3).reshape(model.c.sem_heads, -1)
            freq = valid.flatten().long().repeat_interleave(idx.size(-1))[None].expand_as(ids)
            dest.scatter_add_(1, ids, freq)
        count = int(schedule.valid[i])
        tokens += count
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
        )
        records.append(record)
        del loss, slots, counters, prepared
        observe(i + 1)
        if progress and (i == 0 or (i + 1) % log_every == 0 or i + 1 == steps):
            progress(record)
    sync(dev)
    elapsed = time.perf_counter() - start
    if tokens != schedule.tokens:
        raise AssertionError("training token coverage")
    opt.zero_grad(set_to_none=True)
    dead, effective = {}, []
    if hits:
        total_hits = torch.stack(list(hits.values())).sum(0)
        p = total_hits.double() / total_hits.sum(-1, keepdim=True).clamp_min(1)
        effective = (-(p * p.clamp_min(1e-30).log()).sum(-1)).exp().tolist()
        dead = {k: float((v == 0).float().mean()) for k, v in {**hits, "union": total_hits}.items()}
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
        attention=backend,
        compiled=compile_model,
        history=records,
        validation=validation,
        sink_preflight=preflight,
        schedule_sha=schedule.sha256,
        optimizer=dict(normuon=model.normuon, cwd=model.cwd),
        main_anchor_mtp_gate_hit=(stats[:5] / tokens).tolist(),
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
        validation_probe=probe.identity,
        clock="synchronized wall from preflight through fixed validation, before full evaluation",
        schedule_sha=schedule.sha256,
        steps=schedule.steps,
        bootstrap_draws=data.DRAWS,
        precision="BF16 autocast, FP32 master parameters, routing and HC controls",
        packages={
            name: importlib.metadata.version(name) for name in ("tokenizers", "numpy", "matplotlib")
        },
        optimizer=dict(
            name="adaptive Muon + AdamW",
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
        )
        reports.emit("evaluation", model=name, tok_s=history["tok_s"])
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
    work = Path("/content") / ("v9_" + a.run_id)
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
