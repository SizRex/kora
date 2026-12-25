"""Attribute a whole logical step to forward scopes and their autograd nodes.

PyTorch on this Windows wheel has CPU Kineto plus the explicit CUDA activity
fallback (HIP events). The two timing mechanisms below are reported separately.
"""

from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from functools import wraps
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

PREFIX = "kora/"


@contextmanager
def scopes(step, capture):
    import v11_core as core
    import v11_frontier as frontier
    import v11_moe as moe
    import v11_semantic as semantic

    with ExitStack() as stack:
        def add(obj, method, label, static=False):
            original = getattr(obj, method)

            @wraps(original)
            def scoped(*args, **kwargs):
                with capture(label):
                    return original(*args, **kwargs)

            stack.enter_context(patch.object(obj, method, staticmethod(scoped) if static else scoped))

        import rocm_fast
        add(rocm_fast._Flash, "apply", "AOTriton_SDPA", static=True)
        for obj, label in ((rocm_fast._HCEntry, "HyperConnection"),
                           (rocm_fast._HCExit, "HC_write_and_combine"),
                           (rocm_fast._QKVLinear, "QKV_RoPE_mix"),
                           (rocm_fast._QKVPost, "QKV_RoPE_mix"),
                           (rocm_fast._Grouped, "MoE_dispatch_GEMM"),
                           (rocm_fast._TiedHead, "chunked_ce")):
            add(obj, "apply", label, static=True)
        add(rocm_fast, "_exit_stage", "MoE_routing_combine")
        add(rocm_fast, "grouped", "MoE_dispatch_GEMM")
        for obj in step.model.modules():
            if "forward" not in vars(obj):
                continue
            if isinstance(obj, frontier.CanonConv):
                add(obj, "forward", "CanonConv")
            elif isinstance(obj, frontier.HyperConnection):
                add(obj, "forward", "HyperConnection")
                add(obj, "write", "HyperConnection")
            elif isinstance(obj, semantic.Semantic):
                add(obj, "forward", "SharedSemBank")
            elif isinstance(obj, core.DepthRoute):
                add(obj, "forward", "DepthRoute")
        add(moe, "dispatch", "MoE_dispatch_GEMM")
        add(moe.RoutedExperts, "forward", "MoE_routing_combine")
        add(F, "scaled_dot_product_attention", "AOTriton_SDPA")
        add(core, "tile_attention", "GQA_expand")
        add(core.CopyDoc, "forward", "CopyDoc_Witness")
        add(core, "target_mass", "CopyDoc_Witness")
        add(core, "apply_confidence", "CopyDoc_Witness")
        add(frontier.CanonConv, "forward", "CanonConv")
        add(frontier.HyperConnection, "forward", "HyperConnection")
        add(frontier.HyperConnection, "write", "HyperConnection", static=True)
        add(semantic.Semantic, "forward", "SharedSemBank")
        add(core.Static, "forward", "Static_Engram")
        add(core.Static, "inject", "Static_Engram")
        add(core.DepthRoute, "forward", "DepthRoute")
        add(core, "chunked_ce", "chunked_ce")
        add(core, "_head_tile", "chunked_ce")
        add(core.Block, "attention", "QKV_RoPE_mix")
        add(frontier.FrontierBlock, "mlp", "shared_dense_MLP")
        add(step.muon, "step", "NorMuon")
        add(step.opt.adamw, "step", "AdamW")
        if getattr(step.opt, "sinkhorn", None) is not None:
            add(step.opt.sinkhorn, "step", "Sinkhorn")
        add(torch.nn.utils, "clip_grad_norm_", "clip_grad_norm")
        add(torch.Tensor, "backward", "backward")
        yield


def summarize(events):
    # The forward sequence number links a differentiable op to its backward
    # node. Unattributed nodes (including leaf accumulation) remain separate.
    owner = {}
    seen = Counter()
    for e in events:
        if e.name.startswith(PREFIX):
            seen[e.name.removeprefix(PREFIX)] += 1
        if e.sequence_nr < 0 or e.scope == 1:
            continue
        p = e.cpu_parent
        while p is not None and not p.name.startswith(PREFIX):
            p = p.cpu_parent
        if p is not None and p.name != PREFIX + "backward":
            owner[e.sequence_nr] = p.name.removeprefix(PREFIX)
    times = defaultdict(lambda: Counter())
    ops = defaultdict(lambda: Counter())
    for e in events:
        node, tag, backward = e, None, False
        while node is not None:
            if node.name.startswith(PREFIX):
                label = node.name.removeprefix(PREFIX)
                if label == "backward":
                    backward = True
                elif tag is None:
                    tag = label
            if node.scope == 1 or node.name.startswith("autograd::engine::evaluate_function"):
                backward = True
                if tag is None and node.sequence_nr >= 0:
                    tag = owner.get(node.sequence_nr)
            node = node.cpu_parent
        name = tag or "other"
        prefix = "bwd" if backward else "fwd"
        for key, value in [("cpu", e.self_cpu_time_total), ("device", e.self_device_time_total)]:
            times[name][prefix + "_" + key + "_ms"] += value / 1000.
            ops[e.name][key + "_ms"] += value / 1000.
        ops[e.name]["calls"] += 1
    return dict(ranges=seen, event_count=len(events), stages=dict(times),
                top_device=sorted(ops.items(), key=lambda e:-e[1]["device_ms"])[:35],
                top_cpu=sorted(ops.items(), key=lambda e:-e[1]["cpu_ms"])[:35],
                attention_ops={k:v for k,v in ops.items() if "efficient_attention" in k or "flash_attention" in k},
                scalar_reads=int(ops["aten::_local_scalar_dense"]["calls"]))


def sync_ranges(step, s, index):
    """Time coarse scopes with explicit stream drains, outside the speed run.

    Autograd assigns sequence numbers at forward node creation. Tag each
    backward node with the innermost matching scope and synchronize only when
    the label changes. This also covers gradients shared by multiple branches.
    """
    import local_arena as lab
    tags, totals, switches = {}, Counter(), Counter()
    active = "other"
    handles = []
    backward = False
    t = time.perf_counter()

    def change(to):
        nonlocal t, active
        if to != active:
            torch.cuda.synchronize()
            now = time.perf_counter()
            totals[active] += (now - t) * 1000
            switches[to] += 1
            active = to
            t = now

    @contextmanager
    def capture(label):
        nonlocal backward
        old = active
        if label == "backward":
            backward = True
        change(("bwd/" if backward else "fwd/") + label)
        lo = torch.autograd._get_sequence_nr()
        try:
            yield
        finally:
            if not backward:
                for seq in range(lo, torch.autograd._get_sequence_nr()):
                    tags.setdefault(seq, label)
            if label == "backward":
                backward = False
            change(old)

    original = torch.Tensor.backward

    def register(tensor, *args, **kwargs):
        change("instrumentation")
        nodes = [tensor.grad_fn]
        seen = set()
        while nodes:
            node = nodes.pop()
            if node is None or node in seen:
                continue
            seen.add(node)
            group = "bwd/" + tags.get(node._sequence_nr(), "other")
            handles.append(node.register_prehook(lambda grad, g=group: change(g)))
            nodes.extend(n for n, _ in node.next_functions)
        change("bwd/other")
        try:
            return original(tensor, *args, **kwargs)
        finally:
            change("instrumentation")
            for h in handles:
                h.remove()
            handles.clear()

    with patch.object(torch.Tensor, "backward", register), scopes(step, capture):
        x, y = s.get(index, torch.device("cuda"))
        torch.cuda.synchronize()
        st = t = time.perf_counter()
        step(x, y, lab.schedule_factor(index + 1, s.steps), s.x[index])
        change("finished")
        wall = (t-st)*1000
    return dict(instrumented_wall_ms=wall, exclusive_ms=dict(totals), boundaries=dict(switches),
                note="Each region transition forces a HIP stream drain. Timing includes Python dispatch and synchronization, excludes explicit hook-install time from named modules. A diagnostic step, separate from unmodified throughput.")


def phase_profile(step, schedule, index):
    import local_arena as lab
    # In this Windows wheel, HIP events can be timestamped in groups at a
    # WDDM flush. Synchronizing each coarse boundary removes attribution lag.
    enqueue, wait = Counter(), Counter()
    torch.cuda.synchronize()
    start = time.perf_counter()

    def mark(name):
        nonlocal start
        t = time.perf_counter()
        torch.cuda.synchronize()
        now = time.perf_counter()
        enqueue[name] += (t-start)*1000
        wait[name] += (now-t)*1000
        start = now

    step.timer = mark
    try:
        x, y = schedule.get(index, torch.device("cuda"))
        mark("input")
        step(x, y, lab.schedule_factor(index + 1, schedule.steps), schedule.x[index])
    finally:
        step.timer = None
    wall = {k: enqueue[k] + wait[k] for k in enqueue}
    return dict(wall_ms=sum(wall.values()), completed_phase_ms=wall, host_call_ms=enqueue,
                explicit_wait_ms=wait, step=index+1)


def host_profile(step, schedule, index):
    import local_arena as lab
    x, y = schedule.get(index, torch.device("cuda"))
    torch.cuda.synchronize()
    with scopes(step, lambda k: torch.profiler.record_function(PREFIX+k)):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            t = time.perf_counter()
            with torch.profiler.record_function(PREFIX+"host_step"):
                step(x, y, lab.schedule_factor(index + 1, schedule.steps), schedule.x[index])
            submit = time.perf_counter()
            torch.cuda.synchronize()
            finish = time.perf_counter()
    events = prof.events()
    outside = sum(e.self_cpu_time_total for e in events if e.name.startswith(PREFIX))
    calls = Counter(e.name for e in events)
    return dict(activities=["CPU"], step=index+1, total_wall_ms=(finish-t)*1000,
                host_step_ms=(submit-t)*1000, final_wait_ms=(finish-submit)*1000,
                scope_self_cpu_ms=outside/1000, aten_calls=sum(n for k,n in calls.items() if k.startswith("aten::")),
                local_scalar_reads=calls["aten::_local_scalar_dense"], top_operators=calls.most_common(24),
                note="Host step includes Python, HIP API calls, dispatcher work, instrumentation and any implicit synchronization. Scope self CPU excludes child operators. This wheel has no native HIP launch trace, so neither number isolates pure launch latency.")


def run_profile(step, schedule, index):
    import local_arena as lab
    if step.micro_b != 6 or not hasattr(step, "muon"):
        raise ValueError("the fine-grained profiler is qualified for B6 x 2 E4")
    print("Profiling a complete B6 x 2 training step", flush=True)
    if step.options.pass2:
        # Keep the WDDM safety fences. Per-operator HIP events and large
        # queues would measure a different execution path on this wheel.
        return dict(activities=["CPU"], cpu_activity=host_profile(step, schedule, index),
                    phase_profile=[phase_profile(step, schedule, i) for i in range(index+1, index+5)],
                    timing_note="Production phase barriers retained. CPU submission includes the waits.")
    ranges = sync_ranges(step, schedule, index)
    print("Synchronized regions complete", flush=True)
    index += 1
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with scopes(step, lambda k: torch.profiler.record_function(PREFIX+k)):
        x, y = schedule.get(index, torch.device("cuda"))
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
            t = time.perf_counter()
            step(x, y, lab.schedule_factor(index + 1, schedule.steps), schedule.x[index])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t
    print("Captured", round(elapsed, 3), "s", flush=True)
    data = summarize(prof.events())
    data.update(activities=list(map(str, activities)), native_activities=sorted(map(str, torch.profiler.supported_activities())),
                instrumented_wall_ms=elapsed*1000, synchronized=ranges, profiled_step=index+1,
                timing_note="Explicit CUDA activity uses the HIP-event fallback. Operator self times include instrumentation. Backward attribution uses autograd sequence numbers. Separately synchronized regions are exclusive and cover two microbatches. Optimizer ranges use the complete logical step.")
    data["cpu_activity"] = host_profile(step, schedule, index+1)
    data["phase_profile"] = [phase_profile(step, schedule, i) for i in range(index+2,index+5)]
    data["availability"] = "The Windows wheel exposes CPU activity natively. CUDA activity uses per-operator HIP events, which may be delayed or nested under WDDM. Prefer completed synchronized regions for elapsed time."
    print("Operator count", data["event_count"], flush=True)
    return data
