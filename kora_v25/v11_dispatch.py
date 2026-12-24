"""Dropless expert execution and a fail-closed CUDA grouped GEMM qualification."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from v11_contract import EXPERTS, TOP_K

ALIGN = 16
LIMIT = 0.02


def aligned(n):
    return ((n + ALIGN - 1) // ALIGN) * ALIGN


def initial_capacity(tokens):
    # At 12 x 1024, each expert has 2560 slots. One token never visits it twice.
    return min(tokens, aligned(math.ceil(1.25 * TOP_K * tokens / EXPERTS)))


def histogram(ids, experts, valid=None):
    flat = ids.reshape(-1)
    weights = (
        torch.ones_like(flat)
        if valid is None
        else valid.reshape(-1, 1).expand(-1, ids.size(-1)).reshape(-1).long()
    )
    return flat.new_zeros(experts).scatter_add_(0, flat, weights)


def layout(ids, experts):
    """Stable order within experts. 'rank' is always local to a single expert."""
    flat = ids.reshape(-1)
    counts = histogram(ids, experts)
    order = torch.argsort(flat, stable=True)
    which = flat.index_select(0, order)
    starts = counts.cumsum(0) - counts
    rank = torch.arange(flat.numel(), device=ids.device) - starts.index_select(0, which)
    return counts, order, which, rank


def restore(rows, order, k):
    return torch.zeros_like(rows).index_copy(0, order, rows).view(-1, k, rows.size(-1))


def exact_rows(rows, counts, up, down, *, reference=False):
    """Sorted ragged linears. Empty slices stay in autograd and receive dense zero gradients."""
    outputs = []
    for e, tile in enumerate(rows.split(counts.tolist(), dim=0)):
        if reference:
            # Jagged group lengths change BLAS reduction trees. The CPU
            # inference oracle accumulates in FP64, without padding any GEMM.
            u = F.relu(F.linear(tile.double(), up[e].double()).float()).square()
            outputs.append(F.linear(u.double(), down[e].double()).float())
        else:
            u = F.relu(F.linear(tile, up[e])).square()
            outputs.append(F.linear(u, down[e]))
    return torch.cat(outputs)


def padded_rows(rows, which, rank, counts, up, down, cap, *, trial=False):
    """A fixed-size candidate. The caller must discard the whole overflowing trial.

    Outside a transaction we detect overflow before packing and immediately use
    the exact path. In a compiled transaction a single validity bit rejects the
    entire candidate, including its loss, counters and activations, before backward.
    No invalid index, duplicate write, per-token winner or accepted partial batch.
    """
    experts, dim = len(up), rows.size(-1)
    if cap < 1:
        raise ValueError("positive expert capacity required")
    overflow = counts.max() > cap
    if not trial and cap < len(rows) // TOP_K and bool(overflow):
        return exact_rows(rows, counts, up, down), overflow, counts.sum()
    if trial and experts * cap < len(rows):
        raise ValueError("the trial workspace must fit at least the mean load")
    slot = which * cap + rank
    if trial and cap < len(rows) // TOP_K:
        # A failed candidate is an all-zero scratch transaction. Position i
        # uses scratch row i. No overflowing index reaches index_copy.
        slot = torch.where(overflow, torch.arange(len(rows), device=rows.device), slot)
        rows = torch.where(overflow, 0.0, rows)
    workspace = rows.new_zeros(experts * cap, dim).index_copy(0, slot, rows)
    u = torch.bmm(workspace.view(experts, cap, dim), up.mT)
    y = torch.bmm(F.relu(u).square(), down.mT)
    return y.flatten(0, 1).index_select(0, slot), overflow, counts.new_tensor(experts * cap)


def tile_geometry(assignments, experts=EXPERTS):
    """Fixed work bound for every routing distribution, including total collapse.

    A nonempty expert with t blocks uses at least (t-1)*height+1 real rows.
    Summing this inequality over <= E nonempty experts yields the workspace
    bound below. A tiling never allocates one full sequence per expert.
    """
    if assignments <= 0 or experts <= 0:
        raise ValueError("nonempty dispatch required")
    height = aligned((assignments + 4 * experts - 1) // (4 * experts))
    tiles = (assignments + (height - 1) * min(experts, assignments)) // height
    return tiles, height


def tiled_rows(rows, which, rank, counts, up, down):
    """Split hot groups over multiple equal BMM tiles with a static total size."""
    tiles, height = tile_geometry(len(rows), len(up))
    blocks = (counts + height - 1) // height
    ends = blocks.cumsum(0)
    offset = (ends - blocks).index_select(0, which) * height + rank
    # Assign whole blocks to physical matrices. Unused trailing blocks have
    # zero inputs and zero adjoints. No real token is sent to a dummy block.
    ids = torch.arange(tiles, device=rows.device)
    owner = (ids[:, None] >= ends[None, :]).sum(-1)
    owner = torch.where(ids < ends[-1], owner, 0)
    packed = rows.new_zeros(tiles * height, rows.size(1)).index_copy(0, offset, rows)
    # Gather before any autocast so the gradient for each expert accumulates
    # in FP32 even if its output spans several low-precision matrix products.
    hidden = torch.bmm(packed.view(tiles, height, -1), up.index_select(0, owner).mT)
    y = torch.bmm(F.relu(hidden).square(), down.index_select(0, owner).mT)
    return y.flatten(0, 1).index_select(0, offset), counts.new_tensor(tiles * height)


def group_plan(counts, which, rank):
    """Reserve one aligned block for an empty group and an unused aligned tail.

    Each group consumes <= count + ALIGN rows. Thus the last cumulative
    offset is always <= extent - ALIGN, including the all-empty corner case.
    """
    sizes = ((counts + ALIGN - 1) // ALIGN).clamp_min(1) * ALIGN
    ends = sizes.cumsum(0)
    position = (ends - sizes).index_select(0, which) + rank
    extent = aligned(len(which)) + (len(counts) + 1) * ALIGN
    if extent >= 2**31:
        raise ValueError("grouped extent exceeds int32 offsets")
    return ends.to(torch.int32), position, extent


def grouped_rows(rows, which, rank, counts, up, down, *, kernel=None):
    """2D x 3D grouped_mm with column-major weights and no out_dtype override."""
    ends, pos, extent = group_plan(counts, which, rank)
    if kernel is None:
        if not rows.is_cuda:
            raise RuntimeError("native grouped_mm requires qualified CUDA BF16")
        kernel = F.grouped_mm
    # Mask ignored tail before the nonlinearity. Reading its uninitialized
    # values can otherwise turn a zero adjoint into NaN.
    with torch.autocast(rows.device.type, enabled=False):
        packed = rows.new_zeros(extent, rows.size(1)).index_copy(0, pos, rows)
        mask = torch.arange(extent, device=rows.device)[:, None] < ends[-1]
        a = kernel(packed, up.mT, offs=ends)
        hidden = F.relu(torch.where(mask, a, 0.0)).square().contiguous()
        out = kernel(hidden, down.mT, offs=ends)
        return out.index_select(0, pos), ends[-1].long()


def dispatch(x, ids, up, down, path, *, capacity=None, trial=False, kernel=None, reference=False):
    """Return all k proposals in their original order, plus physical work and retry state."""
    counts, order, which, rank = layout(ids, len(up))
    k = ids.size(-1)
    rows = x.index_select(0, order // k)
    overflow = counts.new_zeros((), dtype=torch.bool)
    if path == "exact":
        out = exact_rows(rows, counts, up, down, reference=reference)
        work = counts.sum()
    elif path == "padded":
        cap = len(x) if capacity is None else capacity
        out, overflow, work = padded_rows(rows, which, rank, counts, up, down, cap, trial=trial)
    elif path == "tiled":
        out, work = tiled_rows(rows, which, rank, counts, up, down)
    elif path == "cpu_grouped":
        if x.device.type != "cpu" or kernel is not None:
            raise RuntimeError("CPU audit requires the public CPU operator")
        if torch.is_autocast_enabled("cpu"):
            rows, up, down = rows.bfloat16(), up.bfloat16(), down.bfloat16()
        out, work = grouped_rows(rows, which, rank, counts, up, down, kernel=F.grouped_mm)
    elif path == "grouped":
        if kernel is None:
            rows, up, down = rows.bfloat16(), up.bfloat16(), down.bfloat16()
        out, work = grouped_rows(rows, which, rank, counts, up, down, kernel=kernel)
    elif path == "all":
        # Only for the independent all-physical-weights FLOP census.
        all_y = torch.stack(
            [
                F.linear(F.relu(F.linear(x, u)).square(), d)
                for u, d in zip(up.unbind(), down.unbind())
            ],
            1,
        )
        return (
            all_y.gather(1, ids[..., None].expand(-1, -1, x.size(1))),
            counts,
            overflow,
            counts.new_tensor(len(up) * len(x)),
        )
    else:
        raise ValueError(f"unknown dispatch {path!r}")
    return restore(out, order, k), counts, overflow, work


def error_stats(value, reference):
    a, b = value.float(), reference.float()
    delta = (a - b).abs()
    rel = float(delta.norm() / b.norm().clamp_min(1e-12))
    peak = float(delta.max())
    if not math.isfinite(rel) or not math.isfinite(peak) or rel > LIMIT:
        raise ValueError(f"grouped_mm numerical discrepancy: rel={rel:.4g} max={peak:.4g}")
    return dict(relative_l2=rel, max_abs=peak)


def preflight_cases(tokens):
    if tokens < 1:
        raise ValueError("empty preflight")
    base, rem = divmod(tokens * TOP_K, EXPERTS)
    return {
        "uneven": (0, 1, 15, 16, 17, 0, 3, 31, 32, 0, 13, 0),
        "collapsed": tuple(tokens if i in (1, 8) else 0 for i in range(EXPERTS)),
        "balanced": tuple(base + int(i < rem) for i in range(EXPERTS)),
    }


def qualify(
    device, width, tokens, *, compile_model=False, kernel=None, dim=512, dtype=torch.bfloat16
):
    """Exercise the actual packing, both projections and all trainable gradients.

    With no injected oracle this function is CUDA only. The CPU test injects a
    deliberately strict grouped ABI stand-in and never confers CUDA eligibility.
    """
    device = torch.device(device)
    if kernel is None:
        if device.type != "cuda" or dtype != torch.bfloat16 or dim != 512:
            raise RuntimeError("native qualification requires CUDA BF16, d=512")
        if not callable(getattr(F, "grouped_mm", None)):
            raise RuntimeError("torch.nn.functional.grouped_mm unavailable")
    if width % ALIGN or dim % ALIGN:
        raise ValueError("unaligned expert features")
    generator = torch.Generator(device=device).manual_seed(4103)
    cases = []
    for label, lengths in preflight_cases(tokens).items():
        counts = torch.tensor(lengths, device=device, dtype=torch.long)
        which = torch.repeat_interleave(torch.arange(EXPERTS, device=device), counts)
        rank = torch.arange(sum(lengths), device=device) - (counts.cumsum(0) - counts)[which]
        ends, pos, extent = group_plan(counts, which, rank)
        assert ends.dtype == torch.int32 and 0 < int(ends[-1]) < extent
        assert bool((ends[1:] > ends[:-1]).all() & (ends % ALIGN == 0).all())
        assert len(pos.unique()) == len(which) and int(pos.max()) < int(ends[-1])

        def rand(*shape):
            return torch.randn(*shape, device=device, generator=generator)

        # FP32 masters with differentiable BF16 casts match production training.
        args = (
            rand(len(which), dim),
            rand(EXPERTS, width, dim) / math.sqrt(dim),
            rand(EXPERTS, dim, width) / math.sqrt(width),
        )
        args = tuple(a.requires_grad_() for a in args)
        dy = rand(len(which), dim).to(dtype)

        def product(x, up, down, w, r, c):
            return grouped_rows(x.to(dtype), w, r, c, up.to(dtype), down.to(dtype), kernel=kernel)[
                0
            ]

        def oracle(x, up, down):
            # The oracle sees neither the packed workspace nor the group offsets.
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
                    k: error_stats(a, b)
                    for k, a, b in zip(
                        ("Y", "dX", "dW_up", "dW_down"), actual, expected, strict=True
                    )
                }
                cases.append(
                    dict(
                        layout=label,
                        backend=backend,
                        lengths=lengths,
                        extent=extent,
                        last_offset=int(ends[-1]),
                        errors=errors,
                    )
                )
    return dict(
        api="torch.nn.functional.grouped_mm",
        device=device.type,
        dtype=str(dtype),
        width=width,
        dim=dim,
        tokens=tokens,
        native=kernel is None,
        cases=cases,
    )


def select_dispatch(model, device, tokens, *, request="auto", compile_model=False):
    """Never select a native path from a version string, CPU result or forward-only probe."""
    device = torch.device(device)
    if request not in {"auto", "grouped", "padded", "tiled", "exact", "cpu_grouped"}:
        raise ValueError("dispatch choice")
    plan = dict(requested=request, path="dense", capacity=None, preflight=None, fallback=None)
    if not model.routed_width:
        return plan
    if request == "exact" and compile_model:
        raise ValueError("ragged exact dispatch requires --no-compile")
    if request == "cpu_grouped" and device.type != "cpu":
        raise RuntimeError("CPU grouped dispatch has no GPU eligibility")
    plan["path"] = "tiled" if request in ("auto", "grouped") else request
    if request in ("auto", "grouped"):
        try:
            if device.type != "cuda":
                raise RuntimeError("native grouped_mm is CUDA only")
            with torch.random.fork_rng(
                devices=[device.index if device.index is not None else torch.cuda.current_device()]
            ):
                report = qualify(device, model.routed_width, tokens, compile_model=compile_model)
            if not report["native"] or report["device"] != "cuda":
                raise RuntimeError("missing native CUDA preflight")
            plan.update(path="grouped", preflight=report)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            if request == "grouped":
                raise RuntimeError("explicit grouped_mm failed qualification") from exc
            # A poisoned context must abort instead of continuing on a corrupt device.
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            plan["fallback"] = f"{type(exc).__name__}: {str(exc)[:280]}"
    if plan["path"] == "padded":
        plan["capacity"] = initial_capacity(tokens)
    model.configure_dispatch(plan["path"], plan["capacity"], verified=plan["preflight"])
    return plan
