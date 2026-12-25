"""Differential checks and serial one-step WDDM qualification on real tokens."""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import math
import os
import sys
import time
import traceback

sys.dont_write_bytecode = True

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import arena_cache
import check_rocm as checks
import rocm_fast_pass3 as fast
import rocm_kernels as p2lib
import rocm_kernels_pass3 as kernels
from rocm_kernels_pass3 import WORK, check, dump, sha

checks.torch = torch
SHAPES = {2: 64, 6: 1024, 12: 1024}


def static(*, sources_only=False):
    base = kernels.pass2_sources()[0] if sources_only else kernels.baseline()
    bounds = checks.static_bounds()
    for b, t in SHAPES.items():
        n = b * t
        cap = (2 * n + 63 * 12) // 64
        check(cap == 12 + (2 * n - 12) // 64 and n % 64 == 0 and n * 16384 < 2**31, "bad capacity")
        check(2 * n <= cap * 64 and cap * 64 * 576 < 2**31 and t <= 1024, "bad extent")
        # A cooperative WMMA wave duplicates rows and columns in lanes 16..31.
        cells = {(2 * i + l // 16, l % 16) for i in range(8) for l in range(32)}
        check(cells == {(i, j) for i in range(16) for j in range(16)}, "WMMA layout")
        bounds[f"guard_B{b}"] = dict(tokens=n, assignment_capacity=cap * 64, wmma_cells=len(cells))
    import rocm_copy_pass3 as cp

    for t in (1, 2, 3, 7, 16, 31, 64, 127, 255, 256, 257, 511, 512, 513, 1023, 1024):
        for tile in (32, 128, 256, 512):
            for backward in (True, False):
                cursor = 0
                for lo, hi, start, end, work in cp.stripes(t, tile, backward):
                    check(
                        cursor == lo and 0 <= start <= lo < hi <= end <= t and hi - lo <= tile, "copy stripe"
                    )
                    check(lo == 0 or start <= lo - 1, "raw diagonal halo")
                    check(
                        lo + work <= end
                        and work <= tile + 1
                        and (not backward or lo + work == min(t, hi + 1)),
                        "indirect halo",
                    )
                    check((24 * (end - start)) * t < 2**31 and 2 * 24 * work * t < 2**31, "copy extent")
                    for i in range(lo, lo + work):
                        if i:
                            check((i - start) * t - 1 >= 0 and i < end, "diagonal read")
                        if backward and i < hi and i + 1 < t:
                            check((i - lo + 1) * t + t - 1 < work * t, "adjoint read")
                    cursor = hi
                check(cursor == t, "incomplete stripes")
    bounds["copy"] = dict(
        halo=16,
        max_query_rows=512,
        max_source_columns=1024,
        legal="i-rel < j <= i",
        vocab_per_lane=64,
        vocab_last=256 * 8 * 8 - 1,
        hash_max=4 * 65536 - 1,
    )
    for rows, cols in ((16385, 512), (65536, 64), (262144, 16), (197, 16), (197, 64), (197, 512)):
        w = min(32, cols // 4)
        r, it = 256 // w, 8 // (cols // (4 * w))
        check(r * it == 8192 // cols and r * w == 256, "balance coverage")
        v = {
            (u // w + i * r, u % w + k * w)
            for u in range(256)
            for i in range(it)
            for k in range(cols // (4 * w))
        }
        check(
            len(v) == 2048 and max(a for a, _ in v) < r * it and max(b for _, b in v) < cols // 4,
            "balance row ownership",
        )
    tiles = []
    for z in range(36):
        i, j = 0, z
        while j > i:
            j -= i + 1
            i += 1
        tiles.append((i, j))
    check(set(tiles) == {(i, j) for i in range(8) for j in range(i + 1)}, "bad triangular mapping")
    cap = (12288 + 63 * 12) // 64
    check(2 * cap * 64 * 576 < 2**31 and cap * 64 >= 12288, "B12 joint tile extent")
    bounds["joint"] = dict(tiles=2 * cap, rows=2 * cap * 64, experts=12, weight_ranges=2)
    bounds["optimizer"] = dict(
        gram_tiles=tiles, gram_lds=20480, balance_vectors=2048, balance_lds=16384, waves=8, sweeps=11
    )
    # Query groups own 32 tokens x two heads. Key groups own 64 tokens x
    # one head. Every physical output has exactly one writer.
    qcells = {((t // 64) * 16 + t % 16, (t // 32) % 2) for t in range(128) if t % 32 < 16}
    kcells = {(t // 32) * 16 + t % 16 for t in range(128) if t % 32 < 16}
    check(
        qcells == {(i, j) for i in range(32) for j in range(2)} and kcells == set(range(64)), "GQA ownership"
    )
    natural = {(2 * (t // 8) + j, t % 8) for t in range(128) for j in range(2)}
    check(natural == {(i, j) for i in range(32) for j in range(8)}, "GQA LDS")
    for n in (128, 6144, 12288):
        for i in range(0, n, 32):
            check(0 <= i <= i + 31 < n and (i + 31) * 512 + 511 < n * 512, "GQA query tail")
        for i in range(0, n, 64):
            check((i + 63) * 256 + 255 < n * 256 and (i + 63) < n, "GQA key tail")
        check(n % 64 == 0 and (n - 1) // 32 * 32 + 31 == n - 1, "GQA last padded tile")
    bounds["gqa"] = dict(
        wave32=True,
        query_heads_per_tile=len(qcells),
        keys_per_tile=len(kcells),
        natural_vectors=len(natural),
        lds_bytes=[19456, 28672, 19456],
    )
    check({(i ^ j) for i in range(64) for j in range(64)} == set(range(64)), "XOR bounds")
    check(4 * 4096 * 64 - 1 < 2**31 and 4 * 12288 * 4 * 64 < 2**31, "semantic read extent")
    bounds["semantic"] = dict(heads=4, shortlist=8, addresses=4, max_slot=4095, last_value=1048575)
    for bit, lo, hi in (
        (16, 0x76543210, 0xFEDCBA98),
        (8, 0xFEDCBA98, 0x76543210),
        (4, 0x32107654, 0xBA98FEDC),
    ):
        for t in range(32):
            src = (((hi if t & 8 else lo) >> (4 * (t % 8))) & 15) + ((t & 16) ^ (16 if bit == 16 else 0))
            check(src == t ^ bit, "permlane selector")
    for bit, mask in ((1, 0xB1), (2, 0x4E)):
        for t in range(32):
            check(((mask >> (2 * (t % 4))) & 3) + (t & ~3) == (t ^ bit), "quad DPP")
    bounds["butterfly"] = [16, 8, 4, 2, 1]
    for n in (128, 6144, 12288):
        for k in range(1, 5):
            check(
                ((n - 1) * k + k - 1) * 512 + 511 == n * k * 512 - 1 and n * k * 512 < 2**31, "anchor index"
            )
        check(3 * (n - 1) + 2 < n * 3 and 2 * n < 2**31, "router index")
    return dict(pass2=base, bounds=bounds)


def native_bounds(name, grid, a):
    x, y, z = grid

    def shape(v, dtype, n, align=4):
        check(
            v.dtype == dtype and v.numel() == n and v.data_ptr() % align == 0,
            (name, tuple(v.shape), str(v.dtype), n, align),
        )

    f, b, i, l = torch.float32, torch.bfloat16, torch.int32, torch.long
    if name == "engram":
        left, right, aa, bb, ids, n, dual = a
        check(n <= 12288 and x == (n + 255) // 256 and dual in (0, 1), "hash grid")
        for v in (left, right):
            shape(v, l, n * (4 if dual else 1), 8)
        for v in (aa, bb, ids):
            shape(v, l, n, 8)
    elif name == "copy_ce":
        check(0 < x <= 4096 and y == z == 1, "CE grid")
        shape(a[0], b, x * 16384, 16)
        shape(a[1], f, x * 4, 16)
        shape(a[2], f, x * 4, 16)
        shape(a[3], f, x * 2, 8)
        shape(a[4], l, x, 8)
        for v in a[5:7]:
            shape(v, f, x)
        shape(a[7], torch.bool, x, 1)
        for v in a[8:11]:
            shape(v, f, 1)
    elif name in ("copy_forward", "copy_adjoint", "copy_combine"):
        n = 5 if name == "copy_forward" else 6
        t, h, lo, start, pitch = a[-n:][:5]
        batch = y // h
        check(
            h in (1, 2)
            and batch * h == y
            and 1 <= batch <= 12
            and 1 <= t <= 1024
            and x <= 513
            and 0 <= start <= lo < lo + x <= start + pitch <= t
            and (lo == 0 or start < lo)
            and z == 1,
            (name, grid, t, h, lo, start, pitch),
        )
        if name == "copy_forward":
            alpha, st, raw, meta, par, ctrl = a[:6]
            shape(alpha, b, y * x * t, 2)
            shape(st, f, y * t * 8)
            shape(ctrl, f, y * t * 2, 8)
        elif name == "copy_adjoint":
            alpha, pair, credit, raw, ga, meta, par, ctrl, st, up = a[:10]
            rows = a[-1]
            check(x == min(t - lo, rows + 1) and 1 <= rows <= 512, "copy extra row")
            shape(alpha, b, y * rows * t, 2)
            shape(pair, f, 2 * y * x * t, 8)
            shape(credit, f, y * t)
            shape(ga, b, y * x * t, 2)
            shape(ctrl, f, y * t * 2, 8)
            shape(st, f, y * t * 8)
            shape(up, f, y * t * 4, 16)
        else:
            g, parts, dc, pair, raw, meta, par = a[:7]
            work = a[-1]
            check(work == min(t - lo, x + 1), "indirect row count")
            shape(g, b, y * x * t, 2)
            shape(parts, f, y * t * 4, 16)
            shape(dc, f, y * t * 2, 8)
            shape(pair, f, 2 * y * work * t, 8)
        shape(raw, b, y * pitch * t, 2)
        shape(meta, i, batch * t * 5)
        shape(par, f, h * 4, 16)
    elif name == "router_choices":
        n = a[-1]
        check(0 < n <= 12288 and x == (n + 255) // 256 and y == z == 1, "router grid")
        shape(a[0], l, 2 * n, 8)
        shape(a[1], f, n)
        shape(a[2], f, 12 * n, 16)
        shape(a[3], f, 12, 16)
    elif name == "bank_adjoint":
        n, k, add = a[-3:]
        check(
            y == z == 1 and x == (n + 7) // 8 and 0 < n <= 12288 and 1 <= k <= 4 and add in (0, 1),
            "depth grid",
        )
        counts = (
            512 * n,
            512 * n * k,
            512 * x,
            x,
            512 * n,
            512 * n * k,
            512 * n,
            512 * n * k,
            512,
            (k + 1) * n,
            n,
        )
        for v, count in zip(a[:-3], counts, strict=True):
            shape(v, f, count)
    elif name in ("semantic_select", "semantic_grad", "sem_read", "sem_read_grad"):
        if name == "semantic_select":
            ids, raw, left, right, term, b1, b2, n = a
            check(y == 4 and z == 1 and x == (n + 3) // 4 and 0 < n <= 12288, "semantic grid")
            shape(ids, l, n * 16, 8)
            shape(raw, f, n * 16)
            for v in (left, right, term):
                shape(v, f, n * 256)
            for v in (b1, b2):
                shape(v, f, 256)
        elif name == "semantic_grad":
            rows = a[-1]
            check(x * 4 == rows and rows <= 49152 and y == z == 1, "semantic adjoint grid")
            shape(a[3], l, rows * 4, 8)
            shape(a[4], f, rows * 4, 16)
            for v in a[:3]:
                shape(v, f, rows * 64)
        else:
            data, table, ids, prob, n = a[-5:]
            check(x == (4 * n + 7) // 8 and y == z == 1 and n <= 12288, "semantic read grid")
            shape(data, f, n * 256, 8)
            shape(table, f, 16384 * 64, 8)
            shape(ids, l, n * 16, 8)
            shape(prob, f, n * 16, 16)
            check(int(ids.min()) >= 0 and int(ids.max()) < 4096, "invalid semantic slot")
            if name == "sem_read_grad":
                shape(a[0], f, n * 1024, 8)
                shape(a[1], f, n * 16, 16)
    elif name in ("up_squared", "down_squared"):
        up = name == "up_squared"
        m, n = (512, 576) if up else (576, 512)
        src, weights, tiles = a[-3:]
        check(y * 64 == n and z == 1 and tiles.shape == (x, 4) and len(weights) == 12, "MoE grid")
        shape(a[0], b, x * 64 * n, 16)
        shape(src, b, x * 64 * m, 16)
        shape(weights, b, 12 * m * n, 16)
        shape(tiles, i, 4 * x, 16)
        if up:
            shape(a[1], b, x * 64 * n, 16)
        host = tiles.cpu()
        check(
            (host[:, 1] == torch.arange(x) * 64).all()
            and (host[:, 2] >= 0).all()
            and (host[:, 2] <= 64).all()
            and (host[:, 0] >= 0).all()
            and (host[host[:, 2] > 0, 0] < 12).all(),
            "MoE tile bounds",
        )
    elif name == "relu_square":
        n = a[3]
        check(
            0 < n <= 12288 * 2304 // 8 and x == (n + 255) // 256 and y == z == 1 and a[4] in (0, 1),
            "MLP grid",
        )
        for v in a[:3]:
            shape(v, b, n * 8, 16)
    elif name in ("hc_canon", "hc_canon_grad"):
        n, strip, mode = a[-3:]
        check(
            y == z == 1
            and 0 < n <= 12288
            and x == (n + strip - 1) // strip
            and 4 <= strip <= 64
            and mode in (0, 1),
            "HC grid",
        )
        shape(a[-4], l, n, 8)
        shape(a[-5], f, 2048, 8)
        shape(a[-6], f, 512, 8)
        if name == "hc_canon":
            for j, count in enumerate((512, 4, 2, 1024, 1024)):
                shape(a[j], f, n * count)
            shape(a[5], b, 4096)
            if mode:
                shape(a[6], f, n * 4)
                shape(a[7], b, n * 512)
            else:
                shape(a[8], f, n * 512, 8)
        else:
            shape(a[0], f, 1024 * n, 8)
            shape(a[1], f, x * 4096, 8)
            shape(a[2], f, x * 5 * 512, 8)
            if mode:
                shape(a[3], f, 4 * n)
                shape(a[4], b, n * 512)
                shape(a[14], f, n * 4)
                shape(a[15], b, n * 512)
            else:
                for v in a[5:7]:
                    shape(v, f, 512 * n, 8)
            for j, count in zip((7, 8, 9, 10, 12, 13), (512, 4, 1024, 1024, 4, 2)):
                shape(a[j], f, n * count)
            shape(a[11], b, 4096)
    elif name.startswith("gqa_"):
        n = x * (1 if name == "gqa_delta" else 64 if name == "gqa_dkv" else 32)
        check(
            64 <= n <= 12288 and n % 64 == 0 and z == 1 and y == (1 if name == "gqa_delta" else 4), "GQA grid"
        )
        if name == "gqa_delta":
            shape(a[0], f, n * 8)
            for v in a[1:4]:
                shape(v, b, n * 512, 32)
            if a[-1]:
                shape(a[4], b, n * 8, 2)
                shape(a[5], b, n * 8, 2)
        else:
            if name == "gqa_forward":
                out, lse, q, k, v, span, gated, gate, use = a
                shape(gated, b, n * 512, 32)
                if use:
                    shape(gate, b, n * 8, 2)
            else:
                q, k, v, dy, lse, delta, span = a[-7:]
                shape(delta, f, n * 8)
                shape(dy, b, n * 512, 32)
                if name == "gqa_dkv":
                    shape(a[0], b, n * 256, 32)
                    shape(a[1], b, n * 256, 32)
                else:
                    shape(a[0], b, n * 512, 32)
            if name == "gqa_forward":
                shape(out, b, n * 512, 32)
            shape(q, b, n * 512, 32)
            for w in (k, v):
                shape(w, b, n * 256, 32)
            shape(lse, f, n * 8)
            shape(span, i, 2 * n, 8)
            first, last = span.cpu().unbind(-1)
            pos = torch.arange(n)
            check(
                (first >= 0).all()
                and (first <= pos).all()
                and (last > pos).all()
                and (last <= n).all()
                and (first[1:] >= first[:-1]).all()
                and (last[1:] >= last[:-1]).all()
                and (first[first.long()] == first).all()
                and (last[first.long()] == last).all(),
                "GQA boundaries",
            )
    elif name == "gram_poly":
        check(x == 36 and 1 <= y <= 204 and z == 1 and a[3] in (0, 1), "syrk grid")
        for v in a[:2]:
            shape(v, b, y * 512 * 512, 16)
        shape(a[2], f, 3 * y)
    elif name == "true_trace":
        coef, g, desc, r = a
        check(1 <= x <= 204 and r in (64, 256, 512) and y == z == 1, "trace grid")
        shape(coef, f, x * 3)
        shape(g, b, x * r * r, 2)
        shape(desc, torch.uint8, x * 64, 8)
        dims = desc.cpu().view(torch.int32)[:, 10:12]
        check((dims.min(1).values <= r).all() and (dims > 0).all(), "true short side")
    elif name in ("balance_momentum", "balance_sweep"):
        first = name == "balance_momentum"
        m, n = a[4:6] if first else a[6:8]
        rows = 256 // min(32, n // 4) if first else 8192 // n
        check(
            n in (16, 64, 512) and 1 <= m <= 262144 and x == (m + rows - 1) // rows and y == z == 1,
            "balance layout",
        )
        if first:
            shape(a[0], f, m)
            for v in a[1:4]:
                shape(v, f, m * n, 16)
        else:
            for v in a[:2]:
                shape(v, f, m * n, 16)
            shape(a[2], f, n * x)
            shape(a[3], f, m)
            shape(a[4], f, 1)
            shape(a[5], f, n, 16)
            check(0 <= a[8] <= 5, "balance phase")
    elif name == "balance_columns":
        check(x in (16, 64, 512) and y == z == 1 and 1 <= a[2] <= 1025, "balance columns grid")
        shape(a[0], f, x)
        shape(a[1], f, x * a[2])
    else:
        raise ValueError(f"unverified {name}")


class Guard(checks.LaunchGuard):
    def before(self, name, grid, threads, args):
        if name == "polar_scale" and not args[0].is_contiguous():
            dst, src, f, size, init = args
            check(
                not init
                and src.stride() == dst.stride()
                and src.mT.is_contiguous()
                and src.shape == dst.shape
                and src.numel() == grid[1] * size
                and f.numel() == grid[1],
                "invalid physical polar scale view",
            )
            # This elementwise kernel walks the physical storage of both views.
            args = (dst.mT, src.mT, f, size, init)
        if name == "moe_pack8":
            _out, source, order, tiles = args
            valid = tiles[:, 2].cpu().long().view(-1, 1) > torch.arange(64)
            active = order.cpu().view(-1, 64)[valid].long()
            check(
                active.numel() == 2 * len(source)
                and torch.equal(active.sort().values, torch.arange(len(active))),
                "invalid joint packed sources",
            )
        if name in kernels.ABI:
            native_bounds(name, grid, args)
        super().before(name, grid, threads, args)

    def barrier(self, name):
        t = super().barrier(name)
        check(t < 0.050, f"STOP {name}: isolated GPU wait {1000 * t:.3f} ms")
        return t

    def after(self, name, grid, threads, args):
        super().after(name, grid, threads, args)
        check(self.report[name]["max_ms"] < 50.0, f"STOP {name}: {self.report[name]}")


class Fence(TorchDispatchMode):
    """Drain after every dispatched ATen operation. Measure wait separately
    from host setup (notably first-call library initialization and compilation).
    """

    def __init__(self):
        super().__init__()
        self.report = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        start = time.perf_counter()
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - start)
        key = str(func)
        rec = self.report.setdefault(key, dict(calls=0, max_wait_ms=0.0, total_wait_ms=0.0))
        rec["calls"] += 1
        rec["max_wait_ms"] = max(ms, rec["max_wait_ms"])
        rec["total_wait_ms"] += ms
        check(ms < 50.0, f"STOP ATen {key} {ms:.2f} ms")
        return output


@contextlib.contextmanager
def isolated(p3=False):
    modules = [p2lib.module()]
    if p3:
        modules.append(kernels.module())
    guard, fence = Guard(), Fence()
    torch.cuda.synchronize()
    for lib in modules:
        lib.guard = guard
    try:
        with fence:
            yield guard, fence
        guard.barrier("tail")
    finally:
        for lib in modules:
            lib.guard = None


def canary():
    a, b = [
        torch.randint(-16, 17, (16, 16), generator=torch.Generator().manual_seed(i)).bfloat16()
        for i in (0, 1)
    ]
    aa, bb = a.cuda(), b.cuda()
    index = torch.arange(256).reshape(16, 16).bfloat16()
    identity = torch.eye(16, dtype=torch.bfloat16).cuda()
    with isolated() as (g, _):
        o = torch.empty(16, 16, device="cuda")
        p2lib.module().launch("wmma_layout", 1, o, index.cuda(), identity, threads=32)
        layout = o.cpu()
        p2lib.module().launch("wmma_layout", 1, o, aa, bb, threads=32)
    check(torch.equal(layout.bfloat16(), index), "gfx1100 wave32 WMMA permutation")
    lane = checks.compare(layout, index.float(), 1.0e-6)
    product = checks.compare(o.cpu(), a.float() @ b.float().T, 1.0e-6)
    return dict(hip=g.report, exact_bf16_layout=True, layout=lane, product=product)


def cpu_snapshot(pairs):
    return {name: v.detach().contiguous().cpu() for name, v in pairs if v is not None}


def gradients(model):
    return cpu_snapshot((n, p.grad) for n, p in model.named_parameters())


def weight_state(model):
    return cpu_snapshot(model.state_dict().items())


def optimizer_state(opt):
    pairs = []
    for owner, part in opt.state_dict().items():
        for i, record in sorted(part["state"].items()):
            for name, value in sorted(record.items()):
                pairs.append((f"{owner}/{i}/{name}", torch.as_tensor(value)))
    return cpu_snapshot(pairs)


def digest(snapshot):
    h = hashlib.sha256()
    for name, val in sorted(snapshot.items()):
        h.update(name.encode())
        h.update(val.reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def metrics(actual, ref, *, detail=False):
    """Bound CPU scratch even for the full vocab projection and optimizer."""
    check(actual.keys() == ref.keys() and actual, ("mismatched entries", actual.keys() ^ ref.keys()))
    rows = {}
    sa = sb = sd = md = 0.0
    worst = ""
    for k, a in actual.items():
        b = ref[k]
        check(a.shape == b.shape and a.dtype == b.dtype, (k, a.shape, b.shape, a.dtype, b.dtype))
        aa = bb = dd = mx = 0.0
        for u, v in zip(a.reshape(-1).split(1 << 20), b.reshape(-1).split(1 << 20), strict=True):
            u, v = u.float(), v.float()
            d = u - v
            aa += torch.dot(u, u).item()
            bb += torch.dot(v, v).item()
            dd += torch.dot(d, d).item()
            mx = max(mx, d.abs().max().item())
        check(math.isfinite(aa + bb + dd), "nonfinite " + k)
        sa += aa
        sb += bb
        sd += dd
        if mx > md:
            md, worst = mx, k
        if detail:
            rows[k] = [
                mx,
                math.sqrt(dd / max(bb, 1.0e-30)),
                min(1.0, (aa + bb - dd) / (2 * math.sqrt(aa * bb))) if aa * bb else float(aa == bb),
            ]
    out = dict(
        max_diff=md,
        worst=worst,
        relative_l2=math.sqrt(sd / max(sb, 1.0e-30)),
        cosine=min(1.0, (sa + sb - sd) / (2 * math.sqrt(sa * sb))) if sa * sb else float(sa == sb),
        elements=sum(a.numel() for a in actual.values()),
        tensors=len(actual),
    )
    if detail:
        out["per_tensor_max_rel_cos"] = rows
    return out


def compare(actual, ref, *, exact=False, detail=False):
    d = dict(loss_abs=abs(actual["loss"] - ref["loss"]), norm_abs=abs(actual["norm"] - ref["norm"]))
    for key in ("grad", "logits", "weights", "optimizer"):
        if key in actual and key in ref:
            d[key] = metrics(actual[key], ref[key], detail=(detail and key == "grad"))
    if exact:
        check(
            d["loss_abs"] == d["norm_abs"] == 0.0
            and all(v["max_diff"] == 0.0 for v in d.values() if isinstance(v, dict)),
            ("strict", d),
        )
    return d


def check_parity(d):
    # Fast BF16 arithmetic is checked separately from bitwise strict parity.
    check(
        d["loss_abs"] < 0.01
        and d["grad"]["cosine"] > 0.995
        and d["grad"]["relative_l2"] < 0.1
        and d["logits"]["relative_l2"] < 0.05,
        (
            "STOP: divergent single-step result",
            {k: v for k, v in d.items() if k != "grad"},
            {k: v for k, v in d["grad"].items() if k != "per_tensor_max_rel_cos"},
        ),
    )


def collect_logits(step, hidden):
    """Project every logit after backward, in 1024-row chunks, before changing weights."""
    result = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, h in enumerate(hidden):
            for j, part in enumerate(h.reshape(-1, 512).split(1024)):
                result[f"chunk_{len(result):02d}"] = step.model.head(part).detach().cpu()
    return result


def snapshot_update(step, x, y, host, i, total, *, draws=None, capture_state=True):
    model = step.model
    hidden, out = [], {}

    def capture(_, _args, result):
        hidden.append(result.detach())

    def grad(m):
        if sum(len(h) for h in hidden) == step.accum * step.micro_b:
            out["grad"] = gradients(m)
            out["logits"] = collect_logits(step, hidden)
            hidden.clear()

    hook = model.final.register_forward_hook(capture)
    step.on_gradients = grad
    try:
        loss, norm = step.run(x, y, host, i, total, draws=draws)
        torch.cuda.synchronize()
        out.update(loss=float(loss), norm=float(norm))
        check(math.isfinite(out["loss"] + out["norm"]), "nonfinite training result")
        count = int(((y >= 0) & (y != fast.core.BOS)).sum())
        check(
            len(step.last_counts) == 8 and all(int(v.sum()) == count * 2 for v in step.last_counts.values()),
            "lost assignments",
        )
        if capture_state:
            out["weights"] = weight_state(model)
            out["optimizer"] = optimizer_state(step.opt)
        return out
    finally:
        hook.remove()
        step.on_gradients = None


@contextlib.contextmanager
def route_trace(m, record, force=None, paired=False):
    """Diagnose the discontinuity of hard choices. Only the diagnostic eager
    replay can force addresses. Scores and their derivatives stay live.
    """
    from unittest.mock import patch

    import v11_moe as moe
    from v11_semantic import Semantic

    orig = moe.selection
    sem = Semantic.select
    names = {id(l.experts.router.weight): f"expert_{i}" for i, l in enumerate(m.layers) if l.experts}
    snames = {id(s): f"semantic_{i}" for i, s in m.semantic.items()}

    def selection(x, router, bias, **kw):
        key = names[id(router)]
        if force is None:
            result = orig(x, router, bias, **kw)
            addr = result[0].detach().cpu()
            record[key] = torch.cat((record[key], addr), 0) if paired and key in record else addr
            return result
        ids = force[key].to(x.device)
        with torch.autocast(x.device.type, enabled=False):
            logits = torch.nn.functional.linear(x.float(), router.float())
            return ids, logits.gather(-1, ids).softmax(-1), x.new_zeros(len(x))

    def select(reader, left, right, term, replay=None, layer=None):
        key = snames[id(reader)]
        if force is None:
            result = sem(reader, left, right, term, replay, layer)
            addr = result[0].detach().cpu()
            record[key] = torch.cat((record[key], addr), 1) if paired and key in record else addr
            return result
        pos = force[key].to(left.device)
        i, j = pos // 64, pos % 64
        raw = left.gather(-1, i) + right.gather(-1, j) + reader.bonus(term, i, j)
        return pos, raw.softmax(-1)

    with patch.object(moe, "selection", selection), patch.object(Semantic, "select", select):
        yield


def single(s, name, preset, b, *, accum=1, draws=None, force=None):
    """A single real, synchronized update. No event polling or timed loops."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = SHAPES[b]
    x, y = s.get(0, "cuda")
    x, y = (u[: b * accum, :t].contiguous() for u in (x, y))
    host = s.x[0, : b * accum, :t].copy()
    check(int(x.min()) >= 0 and int(x.max()) <= 16384, "token range")
    cp = b == 12 and preset in ("strict", "eager")
    # Long skinny FP32 projections can otherwise use an unordered BLAS reduction.
    torch.use_deterministic_algorithms(cp)
    step = fast.make(name, preset, b, accum=accum, checkpoint=cp)
    routes = {}
    check(force is None or preset == "eager", "only diagnostic eager replay can take addresses")
    paired = b == 12 and preset == "p3" and step.model._joint
    with (
        step.execute(),
        isolated(preset in ("p3", "strict")) as (g, f),
        route_trace(step.model, routes, force, paired),
    ):
        snap = snapshot_update(step, x, y, host, 1, s.steps, draws=draws)
    snap["routes"] = routes
    report = dict(
        preset=preset,
        b=b,
        t=t,
        accum=accum,
        loss=snap["loss"],
        grad_norm=snap["norm"],
        peak_allocated_gib=torch.cuda.max_memory_allocated() / fast.GIB,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / fast.GIB,
        reference_checkpoint=cp,
        deterministic_algorithms=cp,
        hip=g.report,
        aten=f.report,
        max_hip_ms=max([r["max_ms"] for r in g.report.values()] or [0.0]),
        max_aten_wait_ms=max(r["max_wait_ms"] for r in f.report.values()),
        assignments=int((y >= 0).sum()) * 16,
        lost=0,
    )
    torch.use_deterministic_algorithms(False)
    print(
        name,
        preset,
        b,
        "loss",
        snap["loss"],
        "norm",
        snap["norm"],
        "peak",
        round(report["peak_allocated_gib"], 3),
        "HIP",
        round(report["max_hip_ms"], 3),
        "ATen",
        round(report["max_aten_wait_ms"], 3),
        flush=True,
    )
    return snap, report


def guard_case(name, b, presets):
    static()
    s = fast.schedule()
    device = fast.prepare_device()
    results = dict(
        device=device,
        shape=[b, SHAPES[b]],
        model=name,
        schedule=s.sha256,
        canary=canary(),
        runs={},
        checks={},
        static_verified=True,
        engine_hash=kernels.engine_hash(),
    )
    if "p3" in presets or "strict" in presets:
        results.update(build_id=kernels.build_id(), binary=sha(kernels.qualified_path().read_bytes()))
    ref = None
    common_draws = None
    if b == 12 and "p3" in presets:
        generator = torch.Generator(device="cuda").manual_seed(fast.SEED)
        masks = [
            (
                torch.rand(6, 1, 1, device="cuda", generator=generator),
                torch.rand(6, 1024, device="cuda", generator=generator),
            )
            for _ in range(2)
        ]
        common_draws = [tuple(torch.cat(v) for v in zip(*masks))]
        results["common_b6_draws"] = True
    for preset in presets:
        snap, run = single(s, name, preset, b, draws=common_draws)
        results["runs"][preset] = run
        if ref is None:
            ref = snap
        else:
            d = compare(snap, ref, exact=preset == "strict" and presets[0] == "eager", detail=True)
            print(
                preset,
                "delta",
                d["loss_abs"],
                "grad",
                {k: v for k, v in d["grad"].items() if k != "per_tensor_max_rel_cos"},
                "logits",
                d["logits"],
                flush=True,
            )
            if preset in ("p2", "p3") and presets[0] == "eager":
                check(
                    snap["routes"].keys() == ref["routes"].keys() and len(ref["routes"]) == 11, "route trace"
                )
                d["unforced_id_differences"] = {
                    k: int((a != ref["routes"][k]).sum()) for k, a in snap["routes"].items()
                }
                # This is a separate, untimed differential run, never a training shortcut.
                replay, report = single(s, name, "eager", b, force=snap["routes"], draws=common_draws)
                results["runs"][preset + "_eager_replay"] = report
                diag = compare(snap, replay, detail=True)
                print(
                    "route-conditioned",
                    diag["loss_abs"],
                    diag["grad"]["cosine"],
                    diag["grad"]["relative_l2"],
                    diag["logits"]["relative_l2"],
                    flush=True,
                )
                check_parity(diag)
                d["eager_with_same_choices"] = diag
                del replay
            else:
                check_parity(d)
            results["checks"][preset] = d
        del snap
        gc.collect()
    return results


def compare_batches(name, preset):
    static()
    s = fast.schedule()
    device = fast.prepare_device()
    canary()
    # Match the interleaved two B6 dropout streams exactly, including the
    # pointer draws. Otherwise a single rand(12,...) changes the experiment.
    generator = torch.Generator(device="cuda").manual_seed(fast.SEED)
    parts = [
        (
            torch.rand(6, 1, 1, device="cuda", generator=generator),
            torch.rand(6, 1024, device="cuda", generator=generator),
        )
        for _ in range(2)
    ]
    full = [tuple(torch.cat(group, dim=0) for group in zip(*parts, strict=True))]
    ref, six = single(s, name, preset, 6, accum=2, draws=parts)
    test, twelve = single(s, name, preset, 12, draws=full)
    out = compare(test, ref, detail=True)
    exact = out["loss_abs"] == out["norm_abs"] == 0.0 and all(
        out[k]["max_diff"] == 0.0 for k in ("grad", "logits", "weights", "optimizer")
    )
    out["hash_equal"] = {
        k: digest(test[k]) == digest(ref[k]) for k in ("grad", "logits", "weights", "optimizer")
    }
    out["engine_hash"] = kernels.engine_hash()
    out.update(
        model=name,
        preset=preset,
        device=device,
        B6A2=six,
        B12A1=twelve,
        identical_draws=True,
        exact=exact,
        logical_tokens=12288,
    )
    if preset == "p3":
        out["build_id"] = kernels.build_id()
    dump(WORK / f"batch_{name}_{preset}.json", out)
    print(
        "B12 vs B6x2",
        name,
        preset,
        "exact",
        exact,
        "loss_abs",
        out["loss_abs"],
        "logits_max",
        out["logits"]["max_diff"],
        "grad_max",
        out["grad"]["max_diff"],
        "cos",
        out["grad"]["cosine"],
        flush=True,
    )
    if not exact:
        raise RuntimeError("native B12 speed test disabled: the B6 gradients are not bitwise identical")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="F0", choices=fast.MODELS)
    parser.add_argument("--guard", type=int, choices=SHAPES)
    parser.add_argument("--presets", nargs="+", default=["eager", "strict", "p2", "p3"])
    parser.add_argument("--out")
    parser.add_argument("--batch-parity", choices=("eager", "strict", "p2", "p3"))
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    arena_cache.select_cache(args)
    if args.batch_parity:
        compare_batches(args.model, args.batch_parity)
        return
    if args.guard:
        out = guard_case(args.model, args.guard, args.presets)
        name = f"guard_{args.model}_{args.guard}_{args.presets[-1]}.json"
        if set(args.presets) == {"eager", "strict", "p2", "p3"} and not args.out:
            dump(WORK / f"guard_{args.model}_{args.guard}_all.json", out)
    else:
        out, name = static(), "static.json"
    dump(args.out or WORK / name, out)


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
