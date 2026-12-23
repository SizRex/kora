"""Kora v2 arena. Corpus access and real training require the assigned /content GPU."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import importlib.metadata
import json
import math
from pathlib import Path
import time
import zipfile

import torch

import v6_data as data
from v6_contract import REPORTS, arena_options, check_arena, checked_tag, source_sha
from v6_core import configure_attention, masks, commit_readers
from v6_costs import analytical, compare_costs, storage, write_csv
from v6_eval import amp, benchmark, bootstrap, build_tasks, natural, overwrite_docs
from v6_models import Config, Model
from v6_optim import ADAM_PEAK, MUON_PEAK, optimizer
from v6_plots import plot
from v6_state_bench import probe


def schedule_factor(step, steps):
    """The one-based arena warmup and cosine decay to 10%."""
    warm = max(1, min(steps//3, max(50, round(.03*steps))))
    return min(1., step/warm) * (.55 + .45*math.cos(math.pi*max(0, step-warm)/max(1, steps-warm)))


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def train(model, schedule, dev, compile_model, progress=None, log_every=200):
    """Use one shape for all steps. Truncate gradients only at the lane boundary."""
    model.train()
    bs = schedule.x.shape[1]
    backend = configure_attention(model, "auto" if compile_model else "sdpa", batch=bs)
    opt = optimizer(model, dev)
    carry = None if model.delta is None else torch.zeros(bs, 4, 32, 32, device=dev)
    stats = torch.zeros(5, device=dev, dtype=torch.float64)
    hits = {key: torch.zeros(model.c.sem_heads, model.c.sem_side**2,
                             dtype=torch.int64, device=dev) for key in model.semantic}
    controls = torch.zeros(3, 4, device=dev)
    records = []

    def step_graph(x, y, state, prepared):
        objective, info = model(x, y, state=state, prepared=prepared)
        slots = {key: reader["slots"] for key, reader in info["semantic"].items()}
        valid = y >= 0
        ptr = info["pointer"]
        s = torch.cat((info["loss_parts"] * valid.sum(),
                       (ptr["lam"].detach() * valid).sum().reshape(1),
                       ((ptr["target_mass"] > 0) & valid).sum().reshape(1)))
        return objective, info["state"], slots, s, info.get("delta_stats")

    run_step = torch.compile(step_graph, fullgraph=True, dynamic=False) if compile_model else step_graph
    steps, tokens = schedule.steps, 0
    warmup = min(5, steps-1)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    sync(dev)
    start = time.monotonic()
    for i in range(steps):
        if i == warmup:
            sync(dev)
            steady, start_tokens = time.monotonic(), tokens
        x, y = schedule.get(i, dev)
        prepared = masks(x, None, None, model.pack_documents)
        opt.zero_grad(set_to_none=True)
        fraction = schedule_factor(i+1, steps)
        for group in opt.param_groups:
            group["lr"] = fraction * ADAM_PEAK * group["mult"]
        with amp(dev):
            loss, state, slots, counters, diagnostic = run_step(x, y, carry, prepared)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if dev.type == "cuda":
            torch._assert_async(torch.isfinite(grad_norm) & torch.isfinite(loss.detach()), "nonfinite update")
        elif not (torch.isfinite(grad_norm) and torch.isfinite(loss.detach())):
            raise FloatingPointError("nonfinite update")
        opt.step()
        valid = y >= 0
        commit_readers(model.semantic, slots, valid, True)
        if state is not None:
            carry = state.detach()
            controls += diagnostic
        stats += counters
        for key, idx in slots.items():
            dest = hits[key]
            ids = idx.permute(2, 0, 1, 3).reshape(model.c.sem_heads, -1)
            freq = valid.flatten().long().repeat_interleave(idx.size(-1))[None].expand_as(ids)
            dest.scatter_add_(1, ids, freq)
        tokens += int(schedule.valid[i])
        if i == 0 or (i+1) % log_every == 0 or i+1 == steps:
            sync(dev)
            record = dict(step=i+1, steps=steps, tokens=tokens, objective=float(loss.detach()),
                          gradient_norm=float(grad_norm), seconds=time.monotonic()-start)
            if state is not None:
                record["state_norm"] = float(state.detach().norm(dim=(-1, -2)).mean())
            records.append(record)
            if progress:
                progress(record)
        del loss, slots, state, prepared
    sync(dev)
    end = time.monotonic()
    if tokens != schedule.tokens:
        raise AssertionError("training token coverage")
    opt.zero_grad(set_to_none=True)
    total_hits = torch.stack(list(hits.values())).sum(0)
    p = total_hits.double() / total_hits.sum(-1, keepdim=True).clamp_min(1)
    return dict(tokens=tokens, steps=steps, warmup_steps=warmup, seconds=end-start,
                tok_s=(tokens-start_tokens)/max(1e-9, end-steady), all_tok_s=tokens/max(1e-9, end-start),
                peak_vram_bytes=torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else 0,
                attention=backend, compiled=compile_model, history=records,
                main_anchor_mtp_gate_hit=(stats/tokens).tolist(),
                negative_abs_z_alpha=(controls/steps).tolist() if model.delta else None,
                semantic_dead={k: float((v == 0).float().mean()) for k, v in {**hits, "union": total_hits}.items()},
                effective_slots=(-(p*p.clamp_min(1e-30).log()).sum(-1)).exp().tolist())


class Reports:
    """Expose complete only after the CRC-checked final snapshot is ready."""
    def __init__(self, work, tag, sha, names):
        self.work, self.tag, self.sha, self.names = work, tag, sha, names
        self.start = time.monotonic()

    def emit(self, stage, *, status="running", **detail):
        state = dict(tag=self.tag, status=status, stage=stage, source_sha=self.sha,
                     models=self.names, seconds=round(time.monotonic()-self.start, 3), detail=detail)
        if status == "error":
            state["error"] = detail.get("error", stage)
        final = status == "complete"
        dest = self.work/("compact.zip" if final else "progress.zip")
        tmp = dest.with_suffix(".part.zip")
        try:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("state.json", json.dumps(state, ensure_ascii=False, allow_nan=False).encode())
                for name in REPORTS[1:]:
                    path = self.work/name
                    if final or path.is_file():
                        z.write(path, name)
            with zipfile.ZipFile(tmp) as z:
                if z.testzip():
                    raise ValueError("archive CRC")
            tmp.replace(dest)
        except Exception as exc:
            if final:
                raise
            data.log("optional snapshot failed", type(exc).__name__)
        data.save(self.work/"state.json", state)
        data.log(stage, detail)


def gpu_cost(m):
    """Same formula checked against FlopCounterMode by the offline release audit."""
    raw, solve, mtp = analytical(m)
    return dict(**storage(m), flops_token=raw+solve, raw_mm_flops_token=raw,
                wy_solve_flops_token=solve, train_forward_flops_token=raw+solve+mtp, mtp_flops_token=mtp)


def run(a, work, reports):
    data.cloud(work)
    data.LOG_PATH = work/"gpu.log"
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    reports.emit("data", mib=a.mib)
    tok, train_ids, val, bench, meta = data.obtain_data(work, a.mib, a.reuse_data_from)
    rare, _ = data.rare_set(train_ids)
    lengths = list(map(len, data.byte_table(tok)))
    tasks = build_tasks(tok, bench)
    overwrite = overwrite_docs(tok)
    schedule = data.PackedSchedule(train_ids, a.batch, seed=a.seed)
    if schedule.tokens != meta["train_tokens"]:
        raise ValueError("manifest token count")
    del bench, train_ids
    meta.update(run_id=a.run_id, models=a.models, config=asdict(Config()), source_sha=reports.sha,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), seed=a.seed,
                batch=a.batch, compile=a.compile, state_probe=a.state_probe,
                probe_steps=a.probe_steps, probe_examples=a.probe_examples, sem_override=a.sem_mode,
                schedule_sha=schedule.sha256, steps=schedule.steps, bootstrap_draws=data.DRAWS,
                precision="BF16 autocast, FP32 master parameters, routing and state",
                packages={name: importlib.metadata.version(name) for name in
                          ("tokenizers", "numpy", "matplotlib", "pyarrow", "requests")},
                optimizer=dict(name="adaptive Muon + AdamW", adam_peak=ADAM_PEAK,
                               muon_peak=MUON_PEAK, clip=1., schedule="v5 warmup and cosine"))
    data.save(work/"manifest.json", meta)
    results, costs = {}, []
    for name in a.models:
        torch.manual_seed(a.seed)
        m = Model(name, sem_mode=a.sem_mode).to(dev)
        cost = gpu_cost(m)
        reports.emit("training", model=name, steps=schedule.steps, mode=m.sem_mode)
        history = train(m, schedule, dev, a.compile,
                        lambda record: reports.emit("training", model=name, **record))
        reports.emit("evaluation", model=name, tok_s=history["tok_s"])
        metrics = natural(m, val, rare, lengths, dev, a.batch, overwrite=overwrite)
        scores = {}
        for key, items in tasks.items():
            reports.emit("benchmark", model=name, task=key)
            scores[key] = benchmark(m, key, items, dev, bs=a.batch)
        metrics.update(cost=cost, train=history, benchmarks=scores, state_probe=None)
        if a.state_probe:
            reports.emit("state_probe", model=name)
            torch.manual_seed(a.seed+1)
            metrics["state_probe"] = probe(
                m, tok, dev, seed=a.seed, steps=a.probe_steps, examples=a.probe_examples,
                batch=max(2, min(8, a.batch)),
                progress=lambda step, loss: reports.emit("state_probe", model=name, step=step, loss=loss))
            reports.emit("post_probe_bpb", model=name)
            metrics["after_probe"] = natural(m, val, rare, lengths, dev, a.batch, guard=False)
        metrics["peak_vram_bytes"] = torch.cuda.max_memory_allocated(dev)
        results[name] = metrics
        costs.append(cost)
        write_csv(work/"costs.csv", compare_costs(costs))
        data.save(work/"results.json", results)
        reports.emit("measured", model=name, mix_bpb=metrics["weighted_bpb"])
        del m
        if a.compile:
            torch.compiler.reset()
        gc.collect()
        torch.cuda.empty_cache()
    ci = bootstrap(results)
    data.save(work/"bootstrap.json", ci)
    plot(work, results, ci)
    reports.emit("finished", status="complete", completed=list(results))


def options(argv=None):
    p = arena_options(argparse.ArgumentParser(description=__doc__, allow_abbrev=False))
    p.add_argument("--run-id", type=checked_tag, required=True)
    return check_arena(p.parse_args(argv))


def main(argv=None):
    a = options(argv)
    work = Path("/content")/("v6_"+a.run_id)
    data.cloud(work)
    if Path(__file__).resolve().parent != work:
        raise ValueError("pilot must run from its verified package")
    if any((work/name).exists() for name in ("gpu.log", "manifest.json", "compact.zip")):
        raise FileExistsError("refusing to overwrite an existing run")
    sha = source_sha(work)
    opts = json.loads((work/"run.json").read_text(encoding="utf8"))
    if opts["source_sha"] != sha or opts["models"] != a.models or opts["tag"] != a.run_id:
        raise ValueError("run identity mismatch")
    reports = Reports(work, a.run_id, sha, a.models)
    try:
        run(a, work, reports)
    except BaseException as exc:
        reports.emit("failed", status="error", error=f"{type(exc).__name__}: {str(exc)[:380]}")
        raise


if __name__ == "__main__":
    main()

