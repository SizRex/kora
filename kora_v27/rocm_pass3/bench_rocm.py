"""Serial local benchmarks. Run in the Windows ROCm venv with -B."""

from __future__ import annotations

import argparse

import arena_cache
import contextlib
import dataclasses
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
FREEZE = ROOT.parents[1] / "kora_v2_freeze"
SEED = 4829
GIB = 1024**3


def imports():
    global lab, torch, np, fast, v10_models, v10_optim
    import local_arena as lab
    import torch
    import numpy as np
    import rocm_fast as fast
    sys.path.insert(0, str(FREEZE / "reference"))
    import v10_models
    import v10_optim
    for module in (v10_models, v10_optim):
        expected = FREEZE / "reference" / (module.__name__ + ".py")
        if Path(module.__file__).resolve() != expected:
            raise ImportError(f"Wrong M0 implementation: expected {expected}")
    torch.set_num_threads(6 if torch.version.hip else 2)


def dump(path, obj):
    if str(path) == "-":
        print("RESULT " + json.dumps(obj, allow_nan=False, ensure_ascii=True), flush=True)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=True) + "\n", encoding="utf-8")


def schedule(cache_root=None):
    # Keep a single set of real examples across all comparisons.
    _, _, train, _, _, _, _, digest = lab.load_local_cache(arena_cache.cache_root(cache_root), 64)
    s = lab.v7_data.PackedSchedule(train, batch=12, context=1024, seed=SEED)
    return s, digest


def make(name, options):
    torch.manual_seed(SEED)
    if name in ("T0", "T0ref", "F5", "F6"):
        import mobius_and_t0d2 as ext
        arm = {"T0": ext.T0, "T0ref": ext.VANILLA, "F5": ext.F5, "F6": ext.F6}[name]
        model = ext.build_model(arm, SEED).train().cuda()
        model._bench_options = ext.configure(model, options)
        return model, ext.optimizer(model)
    if name == "M0":
        model, optim = v10_models.Model("M0_Dense_60M"), v10_optim
    else:
        model, optim = lab.build_model(lab.NAMES[int(name[1])], SEED), lab.v11_optim
    model.train().to("cuda")
    fast.configure(model, options)
    opt = optim.optimizer(model, torch.device("cuda"))
    return model, opt


def setup_step(model, opt, options, micro_b):
    """Use the actual extension runner, including both v9 objective denominators."""
    if hasattr(model, "_bench_options"):
        import mobius_and_t0d2 as ext
        options = model._bench_options
        step = ext.make_step(model, opt, micro_b, 12 // micro_b, options)
        if model.vanilla:
            # DenseStep calls HybridOptimizer.step. Mark the same four boundaries
            # as Step without changing the order or adding a second optimizer.
            step.timer = None
            for label, component in (("normuon", opt.muon), ("sinkhorn", getattr(opt, "sinkhorn", None)),
                                     ("adamw", opt.adamw)):
                if component is None:
                    continue

                def measured(*args, label=label, fn=component.step, **kwargs):
                    if step.timer and label == "normuon":
                        step.timer("clip")
                    result = fn(*args, **kwargs)
                    if step.timer:
                        step.timer(label)
                        if label == "normuon" and getattr(opt, "sinkhorn", None) is None:
                            step.timer("sinkhorn")
                    return result

                component.step = measured
        @contextlib.contextmanager
        def extension_context():
            from unittest.mock import patch
            with contextlib.ExitStack() as stack:
                if model.vanilla and not options.pass2 and options.ce == "hip":
                    # The unchanged v9 adapter resolves hip_ce dynamically.
                    stack.enter_context(patch.object(fast, "hip_ce", fast._legacy_ce))
                    offset_fn = fast.document_offsets
                    stack.enter_context(patch.object(fast, "document_offsets",
                        lambda h, bos, dev: offset_fn(h, bos, dev, pinned=False)))
                stack.enter_context(ext.execution(model, options))
                yield

        return step, extension_context()
    options = fast.for_model(model, options)
    return fast.Step(model, opt, micro_b, 12 // micro_b, options), fast.execution(model, options)


def timed_events():
    # Windows HIP events can be stamped at a later WDDM flush. Time the
    # optimizer between explicit stream drains. No per-layer sync is timed.
    records = {}

    def mark(name):
        if name in ("clip", "normuon", "sinkhorn", "adamw"):
            torch.cuda.synchronize()
            records[name] = time.perf_counter()

    def result():
        pairs = (("clip", "normuon"), ("normuon", "sinkhorn"), ("sinkhorn", "adamw"))
        return {b: (records[b] - records[a]) * 1000 for a, b in pairs}

    return mark, result


def scalar(value):
    return float(value.detach().item()) if torch.is_tensor(value) else float(value)


def digest_model(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def digest_state(optimizer):
    h = hashlib.sha256()
    for component, values in optimizer.state_dict().items():
        h.update(component.encode())
        for i, record in sorted(values["state"].items()):
            h.update(str(i).encode())
            for key, x in sorted(record.items()):
                h.update(key.encode())
                if torch.is_tensor(x):
                    host = x.detach().contiguous().cpu()
                    if not torch.isfinite(host).all():
                        raise ArithmeticError(f"Nonfinite {component} {key}")
                    h.update(host.view(-1).view(torch.uint8).numpy())
                else:
                    h.update(repr(x).encode())
    return h.hexdigest()


def options_for(key, micro_b=6):
    if key == "pass1":
        return fast.pass1_options(micro_b)
    if key == "eager":
        return fast.Options(rms=False, async_stats=False)
    if key == "rms":
        return fast.Options(async_stats=False)
    if key == "strict_rms":
        return dataclasses.replace(fast.fast_options(micro_b, exact=True), rms=True)
    if key == "strict":
        return fast.fast_options(micro_b, exact=True)
    if key == "match_ce":
        return fast.Options(ce="direct", rope=True)
    if key == "match_tiles":
        return fast.Options(dispatch="compact", tile=256)
    if key == "async":
        return fast.Options()
    if key in ("controls", "witness", "bag", "memory", "polar"):
        return dataclasses.replace(fast.fast_options(micro_b), witness=key in ("memory", "witness"),
                                   controls=key == "controls", bag=key in ("memory", "bag"))
    if key == "fast":
        return fast.fast_options(micro_b)
    if key == "direct":
        return fast.Options(depth=True, dispatch="compact", ce="direct")
    if key in ("route","rope","both","static"):
        return dataclasses.replace(options_for("native512"), native_depth=key!="rope",
                                   rope=key!="route",flash=key!="static")
    if key.startswith("native"):
        return dataclasses.replace(options_for("flash"+key[6:]),dispatch="native")
    if key.startswith("flash"):
        return fast.Options(depth=True, dispatch="compact", ce="hip", chunk=1024,canon=True, hc=True,flash=True,tile=int(key[5:] or 256))
    if key.startswith("fused"):
        return fast.Options(depth=True, dispatch="compact", ce="hip", chunk=int(key[5:]),canon=True, hc=True)
    if key in ("canon", "hc", "hip"):
        return fast.Options(depth=True, dispatch="compact", ce="direct",
                            canon=key != "hc", hc=key != "canon")
    if key == "depth":
        return fast.Options(depth=True)
    if key in ("exact", "padded"):
        return fast.Options(depth=True, dispatch=key)
    if key.startswith("tile"):
        return fast.Options(depth=True, dispatch="compact", tile=int(key[4:]))
    if key.startswith(("direct", "checkpoint")):
        mode = "direct" if key.startswith("direct") else "checkpoint"
        return fast.Options(depth=True, dispatch="compact", ce=mode, chunk=int(key[len(mode):]))
    raise ValueError(f"Unknown preset {key}")


def _prime_runtime(s, name, preset):
    """Warm the wheel and code object on a disposable B6 model before B12.
    The actual B12 run is re-seeded with fresh parameters and optimizer state.
    """
    options = options_for(preset, 6)
    model, opt = make(name, options)
    step, execute = setup_step(model, opt, options, 6)
    step.timer, _ = timed_events()
    with execute:
        x, y = s.get(0, "cuda")
        loss, norm = step(x, y, lab.schedule_factor(1, s.steps), s.x[0])
        torch.cuda.synchronize()
        if not math.isfinite(scalar(loss) + scalar(norm)):
            raise ArithmeticError("Nonfinite B6 runtime warmup")


def run(s, name, preset, options, micro_b, steps, warmup, audit=False, profiler=False):
    if 12 % micro_b or not 0 <= warmup < steps:
        raise ValueError("use a divisor of 12 and a nonempty measurement")
    gc.collect()
    torch.cuda.empty_cache()
    if micro_b == 12:
        _prime_runtime(s, name, preset)
        # Reuse the already-drained allocator blocks. Dropping them would
        # put several GiB of WDDM commitment on the first measured step.
        gc.collect()
    torch.cuda.reset_peak_memory_stats()
    model, opt = make(name, options)
    step, execute = setup_step(model, opt, options, micro_b)
    options = step.options
    n = sum(p.numel() for p in model.parameters())
    unused = sum((len(l.experts.up) - 2) * 2 * l.experts.up[0].numel()
                 for l in model.layers if getattr(l, "experts", None) is not None)
    if name == "F5":
        import mobius_and_t0d2 as ext
        unused = n - ext.accounting(model)["active_main_params"]
    if name == "F0":
        assert (n, n - unused) == (103_823_888, 56_637_968)
    if name == "M0":
        assert n == 60_310_672
    print(f"{name} {preset} B{micro_b}x{12 // micro_b} {n:,} parameters, {n-unused:,} active", flush=True)
    values = []
    summaries, wall_steps = [], []
    torch.cuda.synchronize()
    with execute:
        for i in range(steps):
            if i == warmup:
                torch.cuda.synchronize()
                start = time.perf_counter()
            t_step = time.perf_counter()
            timer, result = timed_events()
            step.timer = timer
            timer("start")
            x, y = s.get(i, torch.device("cuda"))
            timer("input")
            loss, norm = step(x, y, lab.schedule_factor(i + 1, s.steps), s.x[i])
            torch.cuda.synchronize()
            elapsed_ms = 1000 * (time.perf_counter() - t_step)
            wall_steps.append(elapsed_ms)
            if micro_b == 12 and elapsed_ms >= 500:
                raise TimeoutError(f"B12 step {i+1} exceeded the safety limit: {elapsed_ms:.2f} ms")
            if not math.isfinite(scalar(loss) + scalar(norm)):
                raise ArithmeticError(f"Nonfinite result at step {i+1}")
            if values and (scalar(loss), scalar(norm)) == (scalar(values[-1][0]), scalar(values[-1][1])):
                raise RuntimeError(f"Stale loss and gradient norm at step {i+1}")
            if os.environ.get("KORA_STEP_LOG"):
                print(i, scalar(loss),scalar(norm), [int(c.sum()) for c in step.last_counts.values()], 
                      round(torch.cuda.max_memory_reserved()/GIB,3), time.monotonic(),flush=True)
            summaries.append(result)
            values.append((loss, norm, step.last_counts))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / GIB
        reserve = torch.cuda.max_memory_reserved() / GIB
        if profiler:
            import profile_rocm
            step.timer = None
            profile = profile_rocm.run_profile(step, s, steps)
    measured = summaries[warmup:]
    moments = [f() for f in measured]
    timing = {k: statistics.mean(m[k] for m in moments) for k in moments[0]}
    optimizer_ms = sum(timing[k] for k in ("normuon", "sinkhorn", "adamw"))
    count = int(s.valid[warmup:steps].sum())
    rate = count / seconds
    ms = 1000 * seconds / (steps - warmup)
    metrics, layer_totals = [], {}
    for i, (loss, norm, hist) in enumerate(values):
        row = dict(step=i+1, loss=scalar(loss), grad_norm_before_clip=scalar(norm))
        if not math.isfinite(row["loss"]) or not math.isfinite(row["grad_norm_before_clip"]):
            raise ArithmeticError(row)
        if hist:
            counts = torch.stack(list(hist.values())).cpu()
            row.update(dead_experts=int((counts == 0).sum()), min_count=int(counts.min()),
                       max_count=int(counts.max()), count_sha256=hashlib.sha256(counts.numpy()).hexdigest())
            if name == "F5":
                # Both mirror sites refer to one physical bank. Report empty
                # per-site choices separately from unused physical experts.
                keys = list(hist)
                banks = torch.stack([counts[keys.index(str(a))] + counts[keys.index(str(b))]
                                     for a, b in ext.PAIRS])
                row.update(empty_site_choices=row["dead_experts"],
                           dead_experts=int((banks == 0).sum()), min_physical_count=int(banks.min()))
            assert (counts.sum(-1) == int(s.valid[i]) * 2).all(), (i, int(s.valid[i]), row, counts.tolist())
            for key, cnt in zip(hist, counts, strict=True):
                layer_totals[key] = cnt.clone() if key not in layer_totals else layer_totals[key] + cnt
        metrics.append(row)
    summary = dict(model=name, preset=preset, settings=dataclasses.asdict(options), parameters=n,
                   active=n-unused, batch=12, micro_batch=micro_b, accum=12//micro_b, sequence=1024,
                   warmup=warmup, measured_steps=steps-warmup, tokens=count, seconds=seconds,
                   tok_s=rate, ms_per_step=ms, event_ms=timing, optimizer_ms=optimizer_ms,
                   optimizer_fraction=optimizer_ms/ms, peak_allocated_gib=peak, peak_reserved_gib=reserve,
                   metrics=metrics, events_by_step=moments, wall_step_ms=wall_steps,
                   phase_barriers=True, b6_runtime_prime=(micro_b == 12), pid=os.getpid(),
                   assignments_checked=sum(len(hist) * int(s.valid[i]) * 2
                                           for i, (_, _, hist) in enumerate(values)))
    if layer_totals:
        total_expected = 2 * int(s.valid[:steps].sum())
        assert all(int(x.sum()) == total_expected for x in layer_totals.values())
        summary["expert_totals"] = {k: v.tolist() for k,v in layer_totals.items()}
        summary["dropped_assignments"] = 0
        summary["active_layer_experts"] = sum(int((v > 0).sum()) for v in layer_totals.values())
        if name == "F5":
            banks = [layer_totals[str(a)] + layer_totals[str(b)] for a,b in ext.PAIRS]
            summary["active_physical_experts"] = sum(int((v > 0).sum()) for v in banks)
    if profiler:
        summary["profile"] = profile
    if audit:
        summary["parameters_finite"] = bool(torch.stack([p.isfinite().all() for p in model.parameters()]).all())
        summary["gradients_finite"] = bool(torch.stack([p.grad.isfinite().all() for p in model.parameters()
                                                        if p.grad is not None]).all())
        assert summary["gradients_finite"]
        summary["state_sha256"] = digest_model(model)
        summary["optimizer_sha256"] = digest_state(opt)
        summary["optimizer_state_finite"] = True
        assert summary["parameters_finite"]
    print(f"{name} {preset} {rate:,.1f} tok/s {ms:.2f} ms/step, optimizer {optimizer_ms:.2f} ms, "
          f"{peak:.3f}/{reserve:.3f} GiB, loss {metrics[0]['loss']:.7f}->{metrics[-1]['loss']:.7f}, "
          f"norm {metrics[0]['grad_norm_before_clip']:.6f}->{metrics[-1]['grad_norm_before_clip']:.6f}", flush=True)
    print({k:round(v,3) for k,v in timing.items()}, flush=True)
    return summary


def host_floor(s, name, preset, b, context, steps=20, warmup=4):
    """Original host probe. A production-fenced step cannot measure the CPU floor."""
    if context == 64 or preset == "fast" or b == 12:
        raise ValueError("Unfenced Pass 2/B12 HIP event probes are disabled on WDDM. See audit_rocm_pass2.json.")
    if context not in (64, 1024) or not 0 <= warmup < steps or 12 % b:
        raise ValueError("use T64/T1024, a divisor of 12 and a nonempty measurement")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    options = options_for(preset, b)
    model, opt = make(name, options)
    step, execute = setup_step(model, opt, options, b)
    records = []
    with execute:
        for i in range(steps):
            x, y = s.get(i, "cuda")
            x, y = x[:, :context].contiguous(), y[:, :context].contiguous()
            h = s.x[i, :, :context].copy()
            a, z = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            a.record()
            start = time.perf_counter()
            loss, norm = step(x, y, lab.schedule_factor(i + 1, s.steps), h)
            submitted = time.perf_counter()
            z.record()
            torch.cuda.synchronize()
            end = time.perf_counter()
            if i and (end - start > 2. or not math.isfinite(scalar(loss) + scalar(norm))
                      or (scalar(loss), scalar(norm)) == (records[-1]["loss"], records[-1]["grad_norm"])):
                raise RuntimeError(f"Invalid or stalled host probe at step {i+1}")
            records.append(dict(step=i + 1, cpu_ms=1000 * (submitted - start),
                                wall_ms=1000 * (end - start), event_ms=a.elapsed_time(z),
                                loss=scalar(loss), grad_norm=scalar(norm)))
    result = dict(T=context, b=b, model=name, preset=preset, warmup=warmup, measurements=records)
    for k, fn in (("median", statistics.median), ("avg", statistics.mean)):
        result[k] = {label: fn(r[label] for r in records[warmup:])
                     for label in ("cpu_ms", "wall_ms", "event_ms")}
    print(name, preset, b, context, result["median"], flush=True)
    return result


def feasibility(s, context=1024, preset="fast"):
    """Scale E4 to a local 510M-class feasibility fixture, not a released checkpoint."""
    torch.manual_seed(SEED)
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(10.49 * GIB / props.total_memory)
    cfg = lab.v11_models.Config(d=896, ff=3264, heads=14, kv=7)
    model = lab.v11_models.Model("E4_MoE_NoMTP", cfg)
    for i in model.sites:
        layer = model.layers[i]
        layer.experts = lab.v11_moe.RoutedExperts(cfg.d, model.routed_width,
            0.02 / math.sqrt(2 * cfg.layers), experts=22)
    n = sum(p.numel() for p in model.parameters())
    active = n - 2*cfg.d*model.routed_width*len(model.sites)*(22-2)
    assert (n, active) == (510742833, 159797553)
    print("Scaled feasibility", n, active, flush=True)
    opt = options_for("native128" if preset == "pass1" else preset, 1)
    if preset == "fast":
        opt = dataclasses.replace(opt, tile=128)
    model.train().cuda()
    fast.configure(model, opt)
    adam, muon = lab.v11_optim.partition(model)
    balanced = lab.v11_optim.sink_groups(model, adam)
    # Split the optimizer batch, never the individual expert or head.
    small = []
    for group in muon:
        if group["params"][0].ndim == 3:
            small.extend(dict(group, params=[p]) for p in group["params"])
        else:
            small.append(group)
    optimizer = lab.v11_optim.HybridOptimizer(adam, small, torch.device("cuda"), balanced)
    train = fast.Step(model, optimizer, 1, 1, opt)
    results = []
    with fast.execution(model, opt):
        for i in range(3):
            x, y = s.get(i, "cuda")
            torch.cuda.synchronize()
            train.timer, phase = timed_events()
            start = time.perf_counter()
            loss, norm = train(x[:1, :context], y[:1, :context], lab.schedule_factor(i+1, s.steps), s.x[i,:1,:context])
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            assert math.isfinite(float(loss)) and math.isfinite(float(norm))
            counts = torch.stack(list(train.last_counts.values()))
            assert (counts.sum(-1) == 2*context).all()
            times = phase()
            results.append(dict(optimizer_ms=sum(times.values()), event_ms=times, loss=float(loss), grad_norm_before_clip=float(norm), seconds=seconds,
                                tok_s=context/seconds, dead_experts=int((counts == 0).sum())))
            print(i, results[-1], torch.cuda.max_memory_reserved()/GIB, flush=True)
    ms = 500 * sum(r["seconds"] for r in results[1:])
    optim = statistics.mean(r["optimizer_ms"] for r in results[1:])
    return dict(pid=os.getpid(), preset=preset, ms_per_step=ms, optimizer_ms=optim, optimizer_fraction=optim / ms,
                description="Scaled E4 feasibility fixture. No separate 510M checkpoint or configuration was supplied.",
                parameters=n, active=active, width=cfg.d, ff=cfg.ff, heads=cfg.heads, kv=cfg.kv,
                experts=22, top_k=2, routed_width=model.routed_width, batch=1, context=context,
                note="Per-layer batches of 22 expert matrices bound optimizer temporaries. Three real updates, first is warmup.",
                runs=results, tok_s=2*context/sum(r["seconds"] for r in results[1:]),
                peak_allocated_gib=torch.cuda.max_memory_allocated()/GIB,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/GIB)


class WindowsMemory:
    """Independent parent observer. Use the actual worker PID, not the venv launcher."""

    def __init__(self):
        import ctypes as ct
        from ctypes import wintypes as wt

        class Value(ct.Structure):
            _fields_ = [("status", wt.DWORD), ("value", ct.c_longlong)]

        class Item(ct.Structure):
            _fields_ = [("name", ct.c_wchar_p), ("data", Value)]

        self.ct, self.item = ct, Item
        self.api = ct.WinDLL("pdh.dll")
        self.query = ct.c_void_p()
        if self.api.PdhOpenQueryW(None, 0, ct.byref(self.query)):
            raise OSError("PDH query unavailable")
        self.counters = []
        for path in (r"\GPU Process Memory(*)\Dedicated Usage", r"\GPU Process Memory(*)\Shared Usage",
                     r"\GPU Engine(*)\Running Time"):
            counter = ct.c_void_p()
            if self.api.PdhAddEnglishCounterW(self.query, path, 0, ct.byref(counter)):
                self.close()
                raise OSError(f"PDH counter unavailable: {path}")
            self.counters.append(counter)

    def close(self):
        self.api.PdhCloseQuery(self.query)

    def values(self, counter):
        ct = self.ct
        size, n = ct.c_ulong(), ct.c_ulong()
        for _ in range(4):
            buf = ct.create_string_buffer(size.value+8192) if size.value else None
            if buf:
                size.value = len(buf)
            code = self.api.PdhGetFormattedCounterArrayW(counter, 0x400, ct.byref(size), ct.byref(n), buf)
            if not code and buf:
                entries = ct.cast(buf, ct.POINTER(self.item))[:n.value]
                return {i.name: i.data.value for i in entries if i.data.status in (0, 1)}
            if not size.value:
                return {}
        raise OSError("PDH instance table changed repeatedly")

    def sample(self):
        if self.api.PdhCollectQueryData(self.query):
            raise OSError("PDH collection failed")
        return [self.values(c) for c in self.counters]


def observed_worker(args):
    """Run one child, observe without writing logs, and reject partial output."""
    import subprocess
    counters = WindowsMemory()
    peak, samples, engines = {}, 0, {}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", HIP_VISIBLE_DEVICES="0",
               KORA_CACHE_ONLY="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    cmd = [sys.executable, "-B", "-X", "utf8", "-u", str(ROOT / "bench_rocm.py"), *args, "--out", "-"]
    child = None
    try:
        d0, _, prev = counters.sample()
        if not prev or not d0 or max(d0.values()) > 2 * GIB:
            raise RuntimeError("PDH unavailable or an existing GPU job still holds memory")
        start = last = time.perf_counter()
        child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        while True:
            try:
                log = child.communicate(timeout=.20)[0].decode("utf-8", "replace")
                break
            except subprocess.TimeoutExpired:
                dedicated, shared, current = counters.sample()
                now = time.perf_counter()
                samples += 1
                for item, amount in dedicated.items():
                    a, b = peak.get(item, (0, 0))
                    peak[item] = max(a, amount), max(b, shared.get(item, 0))
                for key, value in current.items():
                    if key in prev and "engtype_Compute" in key:
                        busy = (value-prev[key]) / (1.e5 * (now-last))
                        engines[key] = max(engines.get(key, 0.), busy)
                prev, last = current, now
                if now-start > 240:
                    raise TimeoutError("Benchmark worker exceeded four minutes")
        lines = [line[7:] for line in log.splitlines() if line.startswith("RESULT ")]
        if child.returncode or len(lines) != 1:
            raise RuntimeError(log[-3000:])
        info = json.loads(lines[0])
        row = info["runs"][0] if info["runs"] else info["scaled"]
        prefix = "pid_" + str(row["pid"]) + "_"
        owned = [(k, v) for k, v in peak.items() if k.startswith(prefix)]
        if not owned:
            raise RuntimeError("PDH never observed the worker")
        key, (dedicated, shared) = max(owned, key=lambda x: x[1][0])
        luid = key[len(prefix):]
        other = max((v for k, v in engines.items() if luid in k and not k.startswith(prefix)), default=0.)
        row["pdh"] = dict(peak_dedicated_mib=dedicated/2**20, peak_shared_mib=shared/2**20,
                          samples=samples, max_other_compute_engine_percent=other)
        if row["peak_reserved_gib"] >= 18 or shared >= GIB:
            raise RuntimeError(f"Outside the qualified memory envelope: {row['pdh']}")
        return info
    finally:
        if child is not None and child.poll() is None:
            subprocess.run(["taskkill.exe", "/PID", str(child.pid), "/T", "/F"],
                           capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            child.wait(timeout=15)
        counters.close()


def paired(args, before_worker=None, on_result=None):
    """Rotate the first case and which implementation goes first in each pair."""
    cases = [(name, b) for name in args.models for b in args.micro_b]
    result = dict(runs=[], summary={}, steps=args.steps, warmup=args.warmup, repeats=args.repeat)
    for rep in range(args.repeat):
        shift = rep % len(cases)
        for name, b in cases[shift:] + cases[:shift]:
            # Use the stable case index so rotation never cancels the reversal.
            index = cases.index((name, b))
            order = ("pass1", "fast") if (rep+index) % 2 == 0 else ("fast", "pass1")
            for preset in order:
                if before_worker is not None:
                    before_worker()
                params = ["--models", name, "--micro-b", str(b), "--presets", preset,
                          "--steps", str(args.steps), "--warmup", str(args.warmup),
                          "--cap-gib", str(args.cap_gib), "--audit"]
                info = observed_worker(params)
                row = info["runs"][0]
                for k in ("schedule_sha256", "cache_generation", "torch", "hip", "arch", "seed"):
                    if result.setdefault(k, info[k]) != info[k]:
                        raise RuntimeError("Worker identity changed")
                row["repeat"] = rep + 1
                result["runs"].append(row)
                if on_result is not None:
                    on_result(result)
                print(rep+1, name, b, preset, round(row["tok_s"], 1), row["pdh"], flush=True)
                if args.out is not None:
                    dump(args.out, result)
    for name, b in cases:
        for preset in ("pass1", "fast"):
            rows = [r for r in result["runs"] if (r["model"], r["micro_batch"], r["preset"]) == (name,b,preset)]
            summary = {k: statistics.median(r[k] for r in rows) for k in
                       ("tok_s","ms_per_step","optimizer_ms","optimizer_fraction")}
            summary.update(mean_tok_s=statistics.mean(r["tok_s"] for r in rows),
                           max_step_ms=max(max(r["wall_step_ms"]) for r in rows),
                           peak_allocated_gib=max(r["peak_allocated_gib"] for r in rows),
                           peak_reserved_gib=max(r["peak_reserved_gib"] for r in rows),
                           peak_shared_mib=max(r["pdh"]["peak_shared_mib"] for r in rows),
                           repeatable=all(all(r[k] == rows[0][k] for k in
                                              ("state_sha256","optimizer_sha256","metrics")) for r in rows))
            result["summary"][f"{name}_B{b}_{preset}"] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--host-floor", type=int, choices=[64, 1024])
    parser.add_argument("--cap-gib", type=float, default=13.5)
    parser.add_argument("--feasibility", type=int, choices=[256,512,1024])
    parser.add_argument("--models", nargs="+", default=["F0"])
    parser.add_argument("--presets", nargs="+", default=["eager", "rms", "fast"])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--micro-b", type=int, nargs="+", default=[6])
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--out", type=Path, default=WORK / "bench.json")
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    arena_cache.select_cache(args)
    if args.paired:
        if args.repeat < 1:
            raise ValueError("use at least one pair")
        dump(args.out, paired(args))
        return
    imports()
    s, digest = schedule()
    gpu = torch.cuda.get_device_properties(0)
    assert "gfx1100" in gpu.gcnArchName and torch.version.hip
    if not 0 < args.cap_gib < 18:
        raise ValueError("use a local memory ceiling below 18 GiB")
    torch.cuda.set_per_process_memory_fraction(args.cap_gib * GIB / gpu.total_memory)
    info = dict(device=gpu.name, arch=gpu.gcnArchName, torch=torch.__version__, hip=torch.version.hip,
                gpu_bytes=gpu.total_memory, schedule_sha256=s.sha256, cache_generation=digest,
                schedule_steps=s.steps, schedule_tokens=int(s.tokens), seed=SEED, dataset_prefix_mib=64,
                runs=[])
    if args.feasibility:
        info["scaled"] = feasibility(s, args.feasibility, args.presets[-1])
        dump(args.out, info)
        return
    for name in args.models:
        for micro in args.micro_b:
            for preset in args.presets:
                if args.host_floor:
                    row = host_floor(s, name, preset, micro, args.host_floor, args.steps, args.warmup)
                else:
                    options = options_for(preset, micro)
                    row = run(s, name, preset, options, micro, args.steps, args.warmup, args.audit, args.profile)
                info["runs"].append(row)
                dump(args.out, info)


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
