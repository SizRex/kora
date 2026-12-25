"""Kora v2.5 Dream Portfolio Pilot (Colab G4 Blackwell CUDA, native grouped_mm & FlexAttention)."""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import re
import statistics
import time
from unittest.mock import patch
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import v11_core
import v11_data as data
import v11_dispatch
import v11_eval
import v11_health
import v11_models
import v11_optim
import v25_arms
import v25_optim
import kora_blackwell_turbo as turbo
import blackwell_triton_ops as pass2_ops
import blackwell_flash_copydoc_ce as flash_ce

TAG_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
REUSE_RE = re.compile(
    r"/content/(?:shared_512m|shared_cache_v5[cd]|shared_cache_v[67]|(?:trimem|frontier|polish|v6|v7)_[a-zA-Z0-9_-]+)"
)

V25_PAYLOAD = (
    "v11_contract.py",
    "v11_models.py",
    "v11_timing.py",
    "v11_fast.py",
    "v11_core.py",
    "v11_semantic.py",
    "v11_frontier.py",
    "v11_dispatch.py",
    "v11_moe.py",
    "v11_health.py",
    "v11_cache.py",
    "v11_optim.py",
    "v11_costs.py",
    "v11_data.py",
    "v11_bayes_guard.py",
    "v11_eval.py",
    "v11_plots.py",
    "v25_arms.py",
    "v25_optim.py",
    "kora_blackwell_turbo.py",
    "blackwell_triton_ops.py",
    "blackwell_flash_copydoc_ce.py",
    "v25_pilot.py",
)

V25_REPORTS = ("state.json", "manifest.json", "results.json", "bootstrap.json", "summary.json")


def v25_source_sha(root: Path) -> str:
    h = hashlib.sha256()
    for name in V25_PAYLOAD:
        h.update(name.encode())
        h.update(hashlib.sha256((root / name).read_bytes()).digest())
    return h.hexdigest()


def schedule_factor_v25(step: int, steps: int, *, zero_floor: bool = False) -> float:
    """One-based warmup + cosine decay to 0.10 (F0) or 0.005 (H4_ZeroFloorTailEMA)."""
    warm = max(1, min(steps // 3, max(50, round(0.03 * steps))))
    cos_val = math.cos(math.pi * max(0, step - warm) / max(1, steps - warm))
    if zero_floor:
        decay = 0.5025 + 0.4975 * cos_val
    else:
        decay = 0.55 + 0.45 * cos_val
    return min(1.0, step / warm) * decay


def sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def preflight_cases_v25(tokens: int, experts: int, top_k: int) -> dict[str, tuple[int, ...]]:
    if tokens < 1:
        raise ValueError("empty preflight")
    base, rem = divmod(tokens * top_k, experts)
    pattern = (0, 1, 15, 16, 17, 0, 3, 31, 32, 0, 13, 0, 7, 19, 0, 2, 29, 5)
    uneven = tuple(pattern[i % len(pattern)] for i in range(experts))
    active_pair = tuple(range(1, min(experts, 1 + top_k)))
    collapsed = tuple(tokens if i in active_pair else 0 for i in range(experts))
    balanced = tuple(base + int(i < rem) for i in range(experts))
    return {"uneven": uneven, "collapsed": collapsed, "balanced": balanced}


def qualify_grouped_v25(
    device,
    experts: int,
    width: int,
    top_k: int,
    tokens: int,
    *,
    compile_model: bool = False,
    kernel=None,
    dim: int = 512,
    dtype=torch.bfloat16,
) -> dict:
    """Fail-closed grouped_mm qualification generalized to arbitrary (experts, width, top_k)."""
    device = torch.device(device)
    if kernel is None:
        if device.type != "cuda" or dtype != torch.bfloat16 or dim != 512:
            raise RuntimeError("native qualification requires CUDA BF16, d=512")
        if not callable(getattr(F, "grouped_mm", None)):
            raise RuntimeError("torch.nn.functional.grouped_mm unavailable")
    if width % v11_dispatch.ALIGN or dim % v11_dispatch.ALIGN:
        raise ValueError("unaligned expert features")
    generator = torch.Generator(device=device).manual_seed(4103 + experts * 31 + top_k)
    cases = []
    for label, lengths in preflight_cases_v25(tokens, experts, top_k).items():
        counts = torch.tensor(lengths, device=device, dtype=torch.long)
        which = torch.repeat_interleave(torch.arange(experts, device=device), counts)
        rank = torch.arange(sum(lengths), device=device) - (counts.cumsum(0) - counts)[which]
        ends, pos, extent = v11_dispatch.group_plan(counts, which, rank)
        assert ends.dtype == torch.int32 and 0 < int(ends[-1]) < extent
        assert bool((ends[1:] > ends[:-1]).all() & (ends % v11_dispatch.ALIGN == 0).all())
        assert len(pos.unique()) == len(which) and int(pos.max()) < int(ends[-1])

        def rand(*shape):
            return torch.randn(*shape, device=device, generator=generator)

        args = (
            rand(len(which), dim),
            rand(experts, width, dim) / math.sqrt(dim),
            rand(experts, dim, width) / math.sqrt(width),
        )
        args = tuple(a.requires_grad_() for a in args)
        dy = rand(len(which), dim).to(dtype)

        def product(x, up, down, w, r, c):
            return v11_dispatch.grouped_rows(
                x.to(dtype), w, r, c, up.to(dtype), down.to(dtype), kernel=kernel
            )[0]

        def oracle(x, up, down):
            return torch.cat(
                [
                    F.linear(F.relu(F.linear(tile, u)).square(), d)
                    for tile, u, d in zip(x.to(dtype).split(lengths), up.to(dtype), down.to(dtype))
                ]
            )

        with torch.enable_grad(), torch.autocast(device.type, enabled=False):
            ref = oracle(*args)
            expected = (ref.detach(), *torch.autograd.grad(ref, args, dy))
            for backend in ("eager", "inductor") if compile_model else ("eager",):
                call = (
                    torch.compile(product, fullgraph=True, dynamic=False)
                    if backend == "inductor"
                    else product
                )
                y = call(*args, which, rank, counts)
                actual = (y.detach(), *torch.autograd.grad(y, args, dy))
                if y.dtype != dtype or y.shape != ref.shape:
                    raise ValueError("grouped output shape or dtype")
                for gradient in actual[2:]:
                    if bool(gradient[counts == 0].count_nonzero()):
                        raise ValueError("nonzero gradient on an empty group")
                errors = {
                    k: v11_dispatch.error_stats(a, b)
                    for k, a, b in zip(("Y", "dX", "dW_up", "dW_down"), actual, expected, strict=True)
                }
                cases.append(
                    dict(
                        layout=label,
                        backend=backend,
                        lengths=list(lengths),
                        extent=extent,
                        last_offset=int(ends[-1]),
                        errors=errors,
                    )
                )
    return dict(
        api="torch.nn.functional.grouped_mm",
        device=device.type,
        dtype=str(dtype),
        experts=experts,
        top_k=top_k,
        width=width,
        dim=dim,
        tokens=tokens,
        native=kernel is None,
        cases=cases,
    )


def select_dispatch_v25(model, device, tokens: int, *, request="auto", compile_model=False) -> dict:
    device = torch.device(device)
    if request not in {"auto", "grouped", "padded", "tiled", "exact", "cpu_grouped"}:
        raise ValueError("dispatch choice")
    plan = dict(requested=request, path="dense", capacity=None, preflight=None, fallback=None)
    if not model.routed_width:
        return plan
    if request == "exact" and compile_model:
        raise ValueError("ragged exact dispatch requires --no-compile")
    plan["path"] = "tiled" if request in ("auto", "grouped") else request
    experts = getattr(model, "moe_experts", 12)
    top_k = getattr(model, "moe_top_k", 2)
    if request in ("auto", "grouped"):
        try:
            if device.type != "cuda":
                raise RuntimeError("native grouped_mm is CUDA only")
            with torch.random.fork_rng(
                devices=[device.index if device.index is not None else torch.cuda.current_device()]
            ):
                report = qualify_grouped_v25(
                    device, experts, model.routed_width, top_k, tokens, compile_model=compile_model
                )
            if not report["native"] or report["device"] != "cuda":
                raise RuntimeError("missing native CUDA preflight")
            plan.update(path="grouped", preflight=report)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            if request == "grouped":
                raise RuntimeError("explicit grouped_mm failed qualification") from exc
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            plan["fallback"] = f"{type(exc).__name__}: {str(exc)[:280]}"
    if plan["path"] == "padded":
        plan["capacity"] = min(tokens, v11_dispatch.aligned(math.ceil(1.25 * top_k * tokens / experts)))
    model.configure_dispatch(plan["path"], plan["capacity"], verified=plan["preflight"])
    return plan


class HealthV25:
    """Dynamic-(E, K) MoE telemetry supporting both E=12/K=2 and E=18/K=3."""

    def __init__(self, model, warmup: int):
        self.sites = tuple(map(str, model.sites))
        self.experts = getattr(model, "moe_experts", 12)
        self.top_k = getattr(model, "moe_top_k", 2)
        self.warmup = warmup
        self.totals = np.zeros((len(self.sites), self.experts + 7), dtype=np.float64)
        self.after_warmup = np.zeros((len(self.sites), self.experts), dtype=np.float64)
        self.alpha = np.zeros((len(self.sites), 4))
        self.streak = np.zeros(len(self.sites), dtype=np.int64)
        self.max_streak = self.streak.copy()
        self.valid = self.steps = self.proposals = self.retries = self.discarded = 0
        self.previous = {}
        self.churn = []
        self.probes = []
        self.peak = 0.0

    @torch.no_grad()
    def probe(self, domain, details, valid):
        if not self.sites:
            return
        ids = torch.stack([row["ids"][valid] for row in details.values()]).cpu()
        # Check all K picked experts per token are pairwise distinct
        for a in range(self.top_k):
            for b in range(a + 1, self.top_k):
                if bool((ids[..., a] == ids[..., b]).any()):
                    raise RuntimeError("duplicate expert on validation")
        prev = self.previous.get(domain)
        fraction = None
        if prev is not None:
            kept = (ids.unsqueeze(-1) == prev.unsqueeze(-2)).any(-1)
            fraction = float((~kept).double().mean())
            self.churn.append((fraction, ids.numel()))
        self.previous[domain] = ids
        counts = torch.stack([torch.bincount(layer.flatten(), minlength=self.experts) for layer in ids])
        self.probes.append(
            dict(step=self.steps, domain=domain, tokens=ids.size(1), turnover=fraction, counts=counts.tolist())
        )

    def record(self, rows, valid, positions, retries, discarded):
        if not self.sites:
            return
        arr = rows.detach().cpu().double().numpy()
        e, k = self.experts, self.top_k
        if (
            arr.shape != self.totals.shape
            or not np.isfinite(arr).all()
            or (arr[:, :e].sum(1) != valid * k).any()
            or (arr[:, e] != 0).any()
            or (arr < 0).any()
        ):
            raise RuntimeError("invalid accepted routing statistics or missing assignments")
        self.steps += 1
        self.valid += valid
        self.retries += retries
        self.discarded += discarded
        self.proposals += len(self.sites) * positions * k
        self.totals += arr
        c = arr[:, :e]
        p = c / (valid * k)
        ratio = p.max(axis=1) * e
        effective = np.exp(-(p * np.log(p.clip(1e-30))).sum(1))
        self.peak = max(self.peak, float(ratio.max()))
        self.alpha += np.column_stack((ratio, p.std(axis=1) * e, effective, (c == 0).sum(1)))
        if self.steps > self.warmup:
            self.after_warmup += c
            self.streak = np.where(ratio > 2.0, self.streak + 1, 0)
            self.max_streak = np.maximum(self.max_streak, self.streak)

    def report(self, model):
        if not self.sites:
            return dict(applicable=False, layers={}, dropped=0, retries=0)
        e, k = self.experts, self.top_k
        layers = {}
        for j, site in enumerate(self.sites):
            row = self.totals[j]
            c = row[:e].astype(np.int64)
            if int(c.sum()) != self.valid * k:
                raise RuntimeError("lost valid expert assignments")
            module = model.layers[int(site)].experts
            layers[site] = dict(
                counts=c.tolist(),
                **v11_health.distribution(c),
                mean_step_max_mean=float(self.alpha[j, 0] / self.steps),
                mean_step_cv=float(self.alpha[j, 1] / self.steps),
                mean_step_effective=float(self.alpha[j, 2] / self.steps),
                mean_step_dead=float(self.alpha[j, 3] / self.steps),
                dead_after_warmup=int((self.after_warmup[j] == 0).sum()),
                consecutive_over_two=int(self.max_streak[j]),
                shared_rms=math.sqrt(float(row[e + 3] / self.valid)),
                routed_rms=math.sqrt(float(row[e + 4] / self.valid)),
                margin=float(row[e + 5] / self.valid),
                top_probability=float(row[e + 6] / self.valid),
                bias=module.bias.detach().tolist(),
                ema=module.ema.detach().tolist(),
            )
        n = len(layers)
        means = {
            key: sum(d[key] for d in layers.values()) / n
            for key in (
                "max_mean", "cv", "effective_experts", "shared_rms", "routed_rms",
                "margin", "top_probability", "mean_step_max_mean", "mean_step_cv", "mean_step_effective",
            )
        }
        work = int(self.totals[:, e + 1].sum())
        dead = sum(d["dead_after_warmup"] for d in layers.values())
        churn = sum(x * w for x, w in self.churn) / sum(w for _, w in self.churn) if self.churn else None
        return dict(
            applicable=True,
            experts=e,
            top_k=k,
            layers=layers,
            **means,
            dead_experts=sum(d["dead_experts"] for d in layers.values()),
            dead_after_warmup=dead,
            peak_step_max_mean=self.peak,
            warmup_steps=self.warmup,
            router_churn=churn,
            valid_assignments=self.valid * n * k,
            assignments=self.proposals,
            executed_rows=work,
            padding_fraction=work / max(1, self.proposals) - 1.0,
            retries=self.retries,
            discarded_candidate_rows=self.discarded,
            dropped=0,
            review_required=bool(dead or self.max_streak.max() >= 20),
        )


def training_graph_v25(model):
    num_experts = getattr(model, "moe_experts", 12)

    def step_graph(x, y, prepared, draws=None):
        objective, info = model.objective(x, y, prepared=prepared, trial=True, draws=draws)
        slots = {key: reader["slots"] for key, reader in info["semantic"].items()}
        valid = (y >= 0) & (y != v11_core.BOS)
        ptr = info["pointer"]
        auxiliary = torch.stack(
            ((ptr["lam"].detach() * valid).sum(), ((ptr["target_mass"] > 0) & valid).sum())
        )
        parts = info["loss_parts"]
        if not model.k:
            parts = torch.cat((parts, parts.new_zeros(1)))
        s = torch.cat((parts * valid.sum(), auxiliary, info["draft_losses"] * valid.sum()))
        return objective, slots, s, v25_arms.v25_routing_stats(info["moe"], valid, num_experts)

    return step_graph


def attempt_v25(model, run_step, x, y, prepared, plan):
    dev = x.device
    e = getattr(model, "moe_experts", 12)
    draws = (torch.rand(len(x), 1, 1, device=dev), torch.rand(x.shape, device=dev))
    check = plan["path"] == "padded" and plan["capacity"] is not None and plan["capacity"] < x.numel()
    if check:
        cpu_state = torch.random.get_rng_state()
        device_state = torch.cuda.get_rng_state(dev) if x.is_cuda else None
    result = run_step(x, y, prepared, draws)
    if not check or not bool(result[3][:, e].any()):
        return result, 0, 0
    work = int(result[3][:, e + 1].sum())
    del result
    torch.random.set_rng_state(cpu_state)
    if x.is_cuda:
        torch.cuda.set_rng_state(device_state, dev)
    model.configure_dispatch("exact")
    try:
        retry = training_graph_v25(model)(x, y, prepared, draws)
    finally:
        model.configure_dispatch("padded", plan["capacity"])
    if bool(retry[3][:, e].any()):
        raise RuntimeError("an exact replay must never overflow")
    return retry, 1, work


def update_v25(model, opt, loss, slots, y, dev, routes, *, freeze_bias=False, meter=None):
    valid = (y >= 0) & (y != v11_core.BOS)
    if not bool(valid.any()):
        return loss.detach().new_zeros(())
    e = getattr(model, "moe_experts", 12)
    k = getattr(model, "moe_top_k", 2)
    if len(model.sites):
        counts = routes[:, :e].sum(1)
        if len(routes) != len(model.sites) or not bool(
            (counts == valid.sum() * k).all()
            & (routes[:, e] == 0).all()
            & torch.isfinite(routes).all()
        ):
            raise RuntimeError("invalid or uncommitted routing transaction")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not bool(torch.isfinite(grad_norm) & torch.isfinite(loss.detach())):
        raise FloatingPointError("nonfinite update")
    if meter is not None:
        if dev.type == "cuda":
            meter.extend((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)))
            meter[0].record()
        else:
            meter.append(time.perf_counter())
    opt.step()
    if meter is not None:
        if dev.type == "cuda":
            meter[1].record()
        else:
            meter.append(time.perf_counter())
    if not freeze_bias:
        model.commit_counts(slots, valid, routes)
    return grad_norm


class _NoopPointer(torch.nn.Module):
    def forward(self, *args, **kwargs):
        return {}


def training_graph_v25_trunk(model):
    """Compiled CUDA-Graph-safe trunk (stops before CopyDoc/CopyCE so Neon Triton head runs fused)."""
    num_experts = getattr(model, "moe_experts", 12)

    def trunk_graph(x, y, prepared, draws=None):
        h, info = model.features(x, prepared=prepared, trial=True, draws=draws)
        slots = {key: reader["slots"] for key, reader in info["semantic"].items()}
        valid = (y >= 0) & (y != v11_core.BOS)
        routes = v25_arms.v25_routing_stats(info["moe"], valid, num_experts)
        return h, slots, routes

    return trunk_graph


def resolve_turbo_config(mode: str) -> turbo.TurboConfig | None:
    if mode == "none":
        return None
    if mode == "bf16_nocg":
        return turbo.TurboConfig(fast_optim=True, fast_ce=True, cudagraphs=False, fp8_recipe=None)
    if mode in ("bf16", "pass2", "pass2_neon"):
        return turbo.TurboConfig(fast_optim=True, fast_ce=True, cudagraphs=True, fp8_recipe=None)
    if mode == "fp8_rowwise":
        return turbo.TurboConfig(fast_optim=True, fast_ce=True, cudagraphs=True, fp8_recipe="rowwise")
    if mode == "fp8_gw_hp":
        return turbo.TurboConfig(fast_optim=True, fast_ce=True, cudagraphs=True, fp8_recipe="rowwise_with_gw_hp")
    if mode == "fp8_tensor":
        return turbo.TurboConfig(fast_optim=True, fast_ce=True, cudagraphs=True, fp8_recipe="tensorwise")
    raise ValueError(f"unknown turbo mode: {mode!r}")


def train_v25(
    model,
    schedule,
    dev,
    compile_model: bool,
    progress=None,
    log_every: int = 200,
    probe=None,
    dispatch: str = "auto",
    turbo_mode: str = "none",
) -> dict:
    """Train one Kora v2.5 arm with H3 cooldown buffers, H4 zero-floor + FP32 TailEMA, and optional Blackwell Turbo."""
    flags = getattr(model, "v25_flags", frozenset())
    use_h3 = "h3" in flags
    use_h4 = "h4" in flags
    use_pass2 = turbo_mode in ("pass2", "pass2_neon")
    use_neon_head = turbo_mode == "pass2_neon"
    tcfg = resolve_turbo_config(turbo_mode)
    fp8_info = None
    if tcfg is not None and tcfg.fp8_recipe and dev.type == "cuda":
        fp8_info = turbo.apply_blackwell_fp8(model, recipe=tcfg.fp8_recipe)

    model.train()
    sync(dev)
    start = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    bs, context = schedule.x.shape[1:]
    plan = select_dispatch_v25(model, dev, bs * context, request=dispatch, compile_model=compile_model)
    plan.update(initial_capacity=plan["capacity"], capacity_changes=[], replay_path="exact")
    plan["layout"] = "per_expert" if plan["path"] == "padded" else plan["path"]
    backend = v11_core.configure_attention(model, "flex" if compile_model else "sdpa", batch=bs)
    if compile_model and backend["attn"] != "flex":
        raise RuntimeError(f"requested FlexAttention unavailable: {backend['fallback']}")
    p2_qual = None
    if use_pass2 and dev.type == "cuda" and compile_model:
        p2_qual = pass2_ops.qualify_grouped(
            dev,
            model.moe_experts,
            model.c.d,
            model.routed_width,
            model.moe_top_k,
            bs * context,
            gated=False,
            fp8=False,
            graph=True,
            compile_model=True,
        )
    if use_pass2:
        opt = pass2_ops.build_pass2_optimizer(model, dev, compile_kernels=(dev.type == "cuda"), triton_sinkhorn=False)
    elif tcfg is not None and tcfg.fast_optim:
        opt = turbo.build_turbo_optimizer(model, dev, compile_kernels=(dev.type == "cuda"))
    else:
        opt = v25_optim.build_v25_optimizer(model, dev)
    stats = torch.zeros(5 + model.k, device=dev, dtype=torch.float64)
    hits = {
        key: torch.zeros(model.c.sem_heads, model.c.sem_side**2, dtype=torch.int64, device=dev)
        for key in model.semantic
    }
    records, validation = [], []
    neon_ce = flash_ce.FusedLinearCopyCE(chunk=1024, use_triton=(dev.type == "cuda")) if use_neon_head else None
    is_dual_ptr = isinstance(model.pointer, v25_arms.DualCopyDoc)
    noop_ptr = _NoopPointer() if use_neon_head else None
    if use_neon_head:
        trunk_fn = training_graph_v25_trunk(model)
        if compile_model and dev.type == "cuda":
            run_trunk = torch.compile(
                trunk_fn,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": True, "epilogue_fusion": True},
            )
            use_cg = True
        elif compile_model:
            run_trunk = torch.compile(trunk_fn, fullgraph=True, dynamic=False)
            use_cg = False
        else:
            run_trunk = trunk_fn
            use_cg = False
        run_step = None
    else:
        step_graph = training_graph_v25(model)
        if compile_model and use_pass2 and dev.type == "cuda":
            run_step = torch.compile(
                step_graph,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": True, "epilogue_fusion": True},
            )
            use_cg = True
        elif compile_model and tcfg is not None and tcfg.cudagraphs and dev.type == "cuda":
            run_step = turbo.compile_step_graph(step_graph, tcfg)
            use_cg = True
        elif compile_model:
            run_step = torch.compile(step_graph, fullgraph=True, dynamic=False)
            use_cg = False
        else:
            run_step = step_graph
            use_cg = False
        run_trunk = None
    steps, tokens = schedule.steps, 0
    warmup = min(20, max(1, steps // 4))
    health = HealthV25(model, warmup)
    eval_at = {round(i * steps / 10) for i in range(11)}
    active = eval_seconds = warm_seconds = 0.0
    warm_tokens = 0
    last_retry = -100
    ema_params = None
    ema_updates = 0
    ema_start = int(0.85 * steps)
    bias_freeze_start = int(0.95 * steps)
    sync(dev)
    setup_seconds = time.perf_counter() - start

    def observe(step, tag=None):
        nonlocal eval_seconds
        if probe is None:
            return
        if tag is None and step not in eval_at:
            return
        before = time.perf_counter()
        values = probe(model, route_observer=health.probe if tag is None else None)
        sync(dev)
        now = time.perf_counter()
        eval_seconds += now - before
        row = dict(step=step, tokens=tokens, seconds=now - start, train_seconds=active, **values)
        if tag is not None:
            row["tag"] = tag
        validation.append(row)
        return row

    observe(0)
    ce_ctx = (
        turbo.turbo_ce_context(tcfg)
        if (tcfg is not None and not use_neon_head)
        else turbo.turbo_ce_context(turbo.TurboConfig(fast_ce=False))
    )
    p2_guard = (
        pass2_ops.cuda_graph_safe_context(model, qualification=p2_qual)
        if (use_pass2 and dev.type == "cuda")
        else contextlib.nullcontext(None)
    )
    p2_fused = pass2_ops.fused_frontier_context(use_pass2 and dev.type == "cuda")
    with p2_guard as g_inputs, p2_fused, ce_ctx:
        for i in range(steps):
            before = time.perf_counter()
            x, y = schedule.get(i, dev)
            opt.zero_grad(set_to_none=True)
            fraction = schedule_factor_v25(i + 1, steps, zero_floor=use_h4)
            for group in opt.param_groups:
                group["lr"] = fraction * v11_optim.ADAM_PEAK * group["mult"]
            if use_h3:
                v25_arms.set_reg_anneal(model, (i + 1) / steps, start=0.80)
            if use_cg:
                torch.compiler.cudagraph_mark_step_begin()
            if g_inputs is not None:
                x, y, prepared, draws = g_inputs.prepare(x, y)
            else:
                prepared = v11_core.masks(x, None, None, model.pack_documents)
                draws = (
                    (torch.rand(len(x), 1, 1, device=dev), torch.rand(x.shape, device=dev))
                    if use_neon_head
                    else None
                )
            with v11_eval.amp(dev):
                if use_neon_head:
                    real_ptr = model._modules["pointer"]
                    model._modules["pointer"] = noop_ptr
                    try:
                        h, slots, routes = run_trunk(x, y, prepared, draws)
                    finally:
                        model._modules["pointer"] = real_ptr
                    retries = discarded = 0
                    prev2, prev = v11_core.history_ids(x, None)
                    doc_id = (x == v11_core.BOS).cumsum(dim=1, dtype=torch.int32)
                    y_clean = y.masked_fill(y == v11_core.BOS, -100)
                    ptr_fn = flash_ce.apply_flash_dual_copydoc if is_dual_ptr else flash_ce.apply_flash_copydoc
                    ptr = ptr_fn(
                        model.pointer,
                        h,
                        x,
                        prev2,
                        prev,
                        doc_id=doc_id,
                        y=y_clean,
                        draw=draws[1],
                        bos_id=v11_core.BOS,
                        missing_id=v11_core.MISSING,
                        block_m=32,
                        block_n=32,
                        use_triton=(dev.type == "cuda"),
                    )
                    anchor_w = (
                        0.08 - 0.07 * v25_arms.cooldown_ramp((i + 1) / steps, start=0.80)
                        if use_h3
                        else float(model.anchor)
                    )
                    out_ce = neon_ce(
                        h,
                        model.emb.weight[: v11_core.V],
                        y_clean,
                        ptr,
                        z_loss=model.c.z_loss,
                        anchor_weight=anchor_w,
                    )
                    loss = out_ce["loss"]
                    valid_m = (y >= 0) & (y != v11_core.BOS)
                    n_val = valid_m.sum().clamp_min(1)
                    main_val = (out_ce["mix"] + out_ce["z_loss"]).sum().detach() / n_val
                    base_val = out_ce["base"].sum().detach() / n_val
                    parts = torch.stack((main_val, base_val, main_val.new_zeros(())))
                    auxiliary = torch.stack(
                        ((ptr["lam"].detach() * valid_m).sum(), ((ptr["target_mass"] > 0) & valid_m).sum())
                    )
                    counters = torch.cat((parts * valid_m.sum(), auxiliary, main_val.new_empty(0)))
                elif g_inputs is not None:
                    result = run_step(x, y, prepared, draws)
                    retries = discarded = 0
                    loss, slots, counters, routes = result
                    del result
                else:
                    result, retries, discarded = attempt_v25(model, run_step, x, y, prepared, plan)
                    loss, slots, counters, routes = result
                    del result
            meter = [] if warmup <= i < warmup + 300 else None
            freeze_bias = use_h4 and (i + 1) > bias_freeze_start
            grad_norm = update_v25(model, opt, loss, slots, y, dev, routes, freeze_bias=freeze_bias, meter=meter)
            if use_h4 and (i + 1) >= ema_start:
                if ema_params is None:
                    ema_params = [p.detach().float().clone() for p in model.parameters()]
                    ema_updates = 1
                elif (i + 1) % 8 == 0 or (i + 1) == steps:
                    alpha_ema = min(1.0, 8.0 / max(8.0, 0.04 * steps))
                    torch._foreach_lerp_(ema_params, [p.detach().float() for p in model.parameters()], alpha_ema)
                    ema_updates += 1
            valid = (y >= 0) & (y != v11_core.BOS)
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
                if i - last_retry <= 32:
                    tiles, height = v11_dispatch.tile_geometry(model.moe_top_k * x.numel(), model.moe_experts)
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
                    )
                )

    ema_info = None
    if ema_params is not None:
        raw_probe_mix = validation[-1]["mix_bpb"] if validation else None
        with torch.no_grad():
            for p, avg in zip(model.parameters(), ema_params, strict=True):
                p.copy_(avg.to(p.dtype))
        ema_probe = observe(steps, tag="tail_ema")
        ema_info = dict(
            ema_updates=ema_updates,
            ema_start_step=ema_start,
            bias_freeze_start_step=bias_freeze_start,
            raw_final_probe_mix=raw_probe_mix,
            ema_final_probe_mix=ema_probe["mix_bpb"] if ema_probe else None,
            ema_probe_delta=(
                (ema_probe["mix_bpb"] - raw_probe_mix)
                if (ema_probe and raw_probe_mix is not None)
                else None
            ),
        )
        del ema_params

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
        validation=validation,
        first_update_seconds=records[0]["train_seconds"],
        dispatch=plan,
        moe_health=report,
        schedule_sha=schedule.sha256,
        optimizer=v25_optim.summarize_optimizer(model, opt),
        tail_ema=ema_info,
        main_anchor_mtp_gate_hit=components,
        semantic_dead=dead,
        effective_slots=effective,
        diagnostics=v25_arms.v25_diagnostics(model),
    )


def obtain_v25_data(work: Path, mib: int, reuse: str):
    """Load verified 256/512 MiB cache, or deterministically slice 64 MiB from verified 256 MiB."""
    base_mib = 256 if mib == 64 else mib
    tok, train_ids, val, bench, meta = data.load_verified(Path(data.reuse_path(reuse)), base_mib, data.CACHE_ROOT)
    if mib == 64:
        lengths = np.asarray(list(map(len, data.byte_table(tok))), dtype=np.int64)
        goals = {k: 64 * data.MIB * w // 100 for k, w in data.MIX.items()}
        sliced = {}
        total_tokens = 0
        total_bytes = 0
        for k, docs in train_ids.items():
            acc, out = 0, []
            for d in docs:
                out.append(d)
                acc += int(lengths[d].sum())
                total_tokens += len(d)
                if acc >= goals[k]:
                    break
            sliced[k] = out
            total_bytes += acc
        train_ids = sliced
        meta = dict(meta, mib=64, source_mib=256, train_tokens=int(total_tokens), train_bytes=int(total_bytes))
    return tok, train_ids, val, bench, meta


class ReportsV25:
    def __init__(self, work: Path, tag: str, sha: str, names: list[str]):
        self.work, self.tag, self.sha, self.names = work, tag, sha, names
        self.start = time.monotonic()
        self.completed: list[str] = []

    def emit(self, stage: str, *, status: str = "running", **detail):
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
                    for name in V25_REPORTS[1:]:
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


def validation_ids(val):
    return {key: [f"{key}-{i}-" + hashlib.sha256(np.asarray(doc, dtype="<u2").tobytes()).hexdigest()
                  for i, doc in enumerate(docs)] for key, docs in val.items()}


def checked_documents(a, b, domain):
    """Refuse reordered IDs or different all-token / rare-token denominators before drawing."""
    ids_a, ids_b = a.get("document_ids"), b.get("document_ids")
    x = np.asarray(a["domains"][domain]["by_document"], dtype=np.float64)
    y = np.asarray(b["domains"][domain]["by_document"], dtype=np.float64)
    if (x.ndim != 2 or x.shape != y.shape or x.shape[1] != 4 or len(x) == 0
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.any(x[:, 1] <= 0) or not np.array_equal(x[:, 1::2], y[:, 1::2])
            or ids_a != ids_b or (ids_a is not None and len(ids_a.get(domain, [])) != len(x))):
        raise ValueError(f"{domain}: validation IDs, order or byte denominators differ")
    return x, y


def validate_preload(results, contract):
    if not isinstance(results, dict) or not results:
        raise ValueError("preload requires a nonempty results.json")
    for key, row in results.items():
        name, _ = v25_arms.resolve_arm("F0" if key == "F0r" else key)
        train = row.get("train", {})
        if (row.get("run_contract") != contract or row.get("token") != key or row.get("canonical") != name
                or row.get("init_seed") != (9059 if key == "F0r" else contract["seed"])
                or row.get("document_ids") != contract["validation_ids"]
                or any(train.get(k) != contract[k] for k in ("steps", "tokens", "schedule_sha"))
                or set(row.get("benchmarks", {})) != set(contract["benchmarks"])):
            raise ValueError(f"{key}: incompatible or incomplete preload. Use the same code, data and training settings.")
        for domain in (*data.MIX, "wiki"):
            checked_documents(row, row, domain)
    return results


def paired_bootstrap_vs_ref(results: dict, ref_name: str, draws: int = 5000, seed: int = 4829) -> dict:
    if ref_name not in results:
        return {}
    ref = results[ref_name]
    out = {}
    for name, row in results.items():
        if name == ref_name:
            continue
        rng = np.random.default_rng(seed)
        deltas = np.zeros(draws, dtype=np.float64)
        for dom, weight in (("en", 0.45), ("cosmo", 0.30), ("code", 0.25)):
            a_arr, b_arr = checked_documents(ref, row, dom)
            b_a, n_bytes = a_arr[:, 0], a_arr[:, 1]
            b_b = b_arr[:, 0]
            idx = rng.integers(0, len(b_a), size=(draws, len(b_a)))
            bpb_a = b_a[idx].sum(axis=1) / n_bytes[idx].sum(axis=1)
            bpb_b = b_b[idx].sum(axis=1) / n_bytes[idx].sum(axis=1)
            deltas += weight * (bpb_b - bpb_a)
        lo, hi = np.quantile(deltas, [0.025, 0.975]).tolist()
        out[name] = dict(
            vs=ref_name,
            delta=float(row["weighted_bpb"] - ref["weighted_bpb"]),
            ci95=[float(lo), float(hi)],
            # Legacy field name retained for consumers of the published bootstrap schema.
            p_better=float((deltas < 0).mean()),
            bootstrap_wins=int((deltas < 0).sum()), draws=draws,
            domain_delta={
                k: float(row["domains"][k]["bpb"] - ref["domains"][k]["bpb"])
                for k in ("en", "cosmo", "code", "wiki")
            },
            rare_delta=float(row["rare_bpb"] - ref["rare_bpb"]),
        )
    return out


def cloud_v25(work: Path):
    if os.name != "posix" or Path.cwd() != Path("/content"):
        raise RuntimeError("Only /content on the GPU runtime may hold corpora")
    if work.is_symlink() or work.resolve().parent != Path("/content") or not work.name.startswith("v25_"):
        raise ValueError("data directory must be /content/v25_<id>")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("requires a BF16 CUDA runtime")


def run(a, work: Path, reports: ReportsV25):
    cloud_v25(work)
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
    tok, train_ids, val, bench, meta = obtain_v25_data(work, a.mib, a.reuse_data_from)
    rare, _ = data.rare_set(train_ids)
    lengths = list(map(len, data.byte_table(tok)))
    tasks = v11_eval.build_tasks(tok, bench) if a.benchmarks else None
    overwrite = v11_eval.overwrite_docs(tok)
    probe = v11_eval.ValidationProbe(val, lengths, dev)
    schedule = data.PackedSchedule(train_ids, a.batch, seed=a.seed)
    if schedule.tokens != meta["train_tokens"]:
        raise ValueError("manifest token count")
    del bench, train_ids
    meta.update(
        run_id=a.run_id,
        models=a.models,
        config=asdict(v11_models.Config()),
        source_sha=reports.sha,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        seed=a.seed,
        batch=a.batch,
        compile=a.compile,
        dispatch=a.dispatch,
        benchmarks_enabled=a.benchmarks,
        validation_probe=probe.identity,
        schedule_sha=schedule.sha256,
        steps=schedule.steps,
        bootstrap_draws=data.DRAWS,
        packages={name: importlib.metadata.version(name) for name in ("tokenizers", "numpy")},
    )
    contract = dict(source_sha=reports.sha, cache_digest=meta["cache_sha256"], mib=a.mib,
                    schedule_sha=schedule.sha256, steps=schedule.steps, tokens=schedule.tokens,
                    seed=a.seed, batch=a.batch, compile=a.compile, dispatch=a.dispatch, turbo=a.turbo,
                    torch=str(torch.__version__), packages=meta["packages"], validation_ids=validation_ids(val),
                    benchmarks=sorted(tasks) if tasks else [])
    meta["run_contract"] = contract
    results = {}
    if a.preload_results:
        pre = json.loads(Path(a.preload_results).read_text(encoding="utf8"))
        results = validate_preload(pre, contract)
    data.save(work / "manifest.json", meta)
    ref_name = "F0" if "F0" in results else a.models[0]
    for token in a.models:
        arm_seed = 9059 if token == "F0r" else a.seed
        canon, _ = v25_arms.resolve_arm("F0" if token == "F0r" else token)
        m = v25_arms.build_v25_model("F0" if token == "F0r" else token, seed=arm_seed).to(dev)
        cen = v25_arms.v25_census(m)
        reports.emit("training", model=token, canonical=canon, steps=schedule.steps, seed=arm_seed)
        history = train_v25(
            m,
            schedule,
            dev,
            a.compile,
            lambda record, name=token: reports.emit("training", model=name, **record),
            probe=probe,
            dispatch=a.dispatch,
            turbo_mode=a.turbo,
        )
        reports.emit(
            "evaluation",
            model=token,
            tok_s=history["tok_s"],
            dispatch=history["dispatch"]["path"],
            retries=history["moe_health"]["retries"],
        )
        metrics = v11_eval.natural(m, val, rare, lengths, dev, a.batch, overwrite=overwrite)
        scores = {}
        if a.benchmarks and tasks is not None:
            for key, items in tasks.items():
                reports.emit("benchmark", model=token, task=key)
                scores[key] = v11_eval.benchmark(m, key, items, dev, bs=a.batch)
        metrics.update(
            token=token,
            run_contract=contract,
            document_ids=contract["validation_ids"],
            canonical=canon,
            init_seed=arm_seed,
            census=cen,
            train=history,
            benchmarks=scores,
            peak_vram_bytes=torch.cuda.max_memory_allocated(dev),
        )
        results[token] = metrics
        data.save(work / "results.json", results)
        ci = paired_bootstrap_vs_ref(results, ref_name, draws=data.DRAWS, seed=a.seed)
        data.save(work / "bootstrap.json", ci)
        summary = {
            k: dict(
                canonical=v["canonical"],
                mix_bpb=v["weighted_bpb"],
                rare_bpb=v["rare_bpb"],
                en=v["domains"]["en"]["bpb"],
                cosmo=v["domains"]["cosmo"]["bpb"],
                code=v["domains"]["code"]["bpb"],
                wiki=v["domains"]["wiki"]["bpb"],
                tok_s=v["train"]["tok_s"],
                all_tok_s=v["train"]["all_tok_s"],
                steps=v["train"]["steps"],
                tokens=v["train"]["tokens"],
                seconds=v["train"]["seconds"],
                dispatch=v["train"]["dispatch"]["path"],
                peak_vram_bytes=v["peak_vram_bytes"],
                peak_reserved_bytes=v["train"]["peak_reserved_bytes"],
                peak_vram_gib=v["peak_vram_bytes"] / 1024**3,
                ci_vs_ref=ci.get(k),
                benchmarks=v["benchmarks"],
            )
            for k, v in results.items()
        }
        data.save(work / "summary.json", summary)
        reports.emit("measured", model=token, mix_bpb=metrics["weighted_bpb"], tok_s=history["tok_s"])
        del m
        if a.compile:
            torch.compiler.reset()
        gc.collect()
        torch.cuda.empty_cache()
    reports.emit("finished", status="complete")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--run-id", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--mib", type=int, choices=(64, 256, 512), default=64)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--seed", type=int, default=4829)
    p.add_argument("--reuse-data-from", default="/content/shared_cache_v7")
    p.add_argument("--dispatch", choices=("auto", "grouped", "tiled", "padded", "exact"), default="auto")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--benchmarks", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--preload-results", default=None)
    p.add_argument(
        "--turbo",
        choices=("none", "bf16_nocg", "bf16", "pass2", "pass2_neon", "fp8_rowwise", "fp8_gw_hp", "fp8_tensor"),
        default="none",
    )
    a = p.parse_args(argv)
    if not TAG_RE.fullmatch(a.run_id):
        p.error("invalid run-id")
    if not REUSE_RE.fullmatch(a.reuse_data_from):
        p.error("invalid reuse-data-from")
    for tok in a.models:
        v25_arms.resolve_arm("F0" if tok == "F0r" else tok)
    return a


def main(argv=None):
    a = parse_args(argv)
    work = Path("/content") / ("v25_" + a.run_id)
    cloud_v25(work)
    if Path(__file__).resolve().parent != work:
        raise ValueError("pilot must run from its verified package")
    if any((work / name).exists() for name in ("gpu.log", "manifest.json", "compact.zip")):
        raise FileExistsError("refusing to overwrite an existing run")
    sha = v25_source_sha(work)
    opts = json.loads((work / "run.json").read_text(encoding="utf8"))
    if opts["source_sha"] != sha or opts["models"] != a.models or opts["tag"] != a.run_id:
        raise ValueError("run identity mismatch")
    reports = ReportsV25(work, a.run_id, sha, a.models)
    try:
        run(a, work, reports)
    except BaseException as exc:
        reports.emit("failed", status="error", error=f"{type(exc).__name__}: {str(exc)[:380]}")
        raise


if __name__ == "__main__":
    main()
