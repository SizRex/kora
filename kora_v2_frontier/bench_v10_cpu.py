"""Paired CPU training throughput. A hardware diagnostic, never a G4 estimate."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from check_v10_native import SOURCES, ROOT, main as offline_main


def identity():
    h = hashlib.sha256()
    for name in (*SOURCES, "v10_optim.py", "pilot_v10_kora_v3.py", "bench_v10_cpu.py"):
        h.update(name.encode())
        h.update((ROOT / name).read_bytes())
    return h.hexdigest()


def run():
    import torch

    from pilot_v10_kora_v3 import training_graph, update, schedule_factor
    from v10_core import masks, BOS, V
    from v10_contract import NAMES
    from v10_models import Model
    from v10_optim import ADAM_PEAK, optimizer

    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert not torch.cuda.is_initialized()
    source = identity()
    device = torch.device("cpu")
    warmup, measured, context = 3, 10, 1024
    names = [NAMES[2], NAMES[4]]
    runs = {}
    timings, losses = {name: [] for name in names}, {name: [] for name in names}
    for name in names:
        torch.manual_seed(4829)
        m = Model(name).train()
        opt = optimizer(m, device)
        # Native CPU Inductor in torch 2.8 supports Flex inference only.
        # Fullgraph Flex backward is tested in the AOTAutograd audit.
        fn = torch.compile(training_graph(m), backend="inductor", fullgraph=True, dynamic=False)
        runs[name] = m, opt, fn

    samples = hashlib.sha256()
    orders = []
    for i in range(warmup + measured):
        gen = torch.Generator().manual_seed(9713 + i)
        template = torch.randint(V, (1, 193), generator=gen)
        y = template[:, torch.arange(context) % 193]
        x = y.roll(1, dims=1)
        x[:, [0, 7, 9, 64, 83, 215 + i, 376, 517, 939]] = BOS
        samples.update(x.numpy().tobytes() + y.numpy().tobytes())
        order = names if (i - warmup) % 2 == 0 else names[::-1]
        if i >= warmup:
            orders.append(order)
        for name in order:
            m, opt, fn = runs[name]
            torch.manual_seed(901 + i)
            fraction = schedule_factor(i + 1, warmup + measured)
            start = time.perf_counter()
            prepared = masks(x, None, False)
            opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:
                group["lr"] = fraction * ADAM_PEAK * group["mult"]
            loss, slots, counters = fn(x, y, prepared)
            grad_norm = update(m, opt, loss, slots, y, device)
            elapsed = time.perf_counter() - start
            assert torch.isfinite(grad_norm) and torch.isfinite(counters).all()
            assert 0 < float(loss.detach()) < math.inf and grad_norm > 0
            if m.fast is not None:
                assert all(p.grad is not None and p.grad.abs().max() > 0 for p in m.fast.parameters())
            losses[name].append(float(loss.detach()))
            if i >= warmup:
                timings[name].append(elapsed)
            print(name, i + 1, "warmup" if i < warmup else "timed",
                  round(elapsed, 4), "s", flush=True)
            del loss, slots, counters
    rates = {name: measured * context / sum(times) for name, times in timings.items()}
    ratios = [a / b for a, b in zip(timings[names[0]], timings[names[1]], strict=True)]
    ratio = rates[names[1]] / rates[names[0]]
    print("D4/D2 CPU Inductor", ratio, rates, flush=True)
    assert source == identity() and not torch.cuda.is_initialized()
    out = dict(status="PASS" if ratio >= 0.9 else "BELOW_TARGET", source_sha=source,
               backend="inductor", fullgraph=True, attention="sdpa", dtype="float32",
               device="cpu", synthetic=True, torch=str(torch.__version__), threads=5,
               batch=1, context=context, training=True, backward=True, optimizer_included=True,
               warmup=warmup, measured=measured, orders=orders, sample_sha=samples.hexdigest(),
               losses=losses, seconds=timings, tok_s=rates, paired_speed_ratios=ratios,
               paired_median=statistics.median(ratios), ratio=ratio, threshold=0.90,
               cuda_executed=False, g4_ratio=None)
    dest = ROOT / "cpu_speed.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="ascii")
    tmp.replace(dest)
    assert ratio >= 0.90, out


if __name__ == "__main__":
    offline_main(run)
