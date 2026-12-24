"""Offline grouped ABI, dropless dispatch and derivative tests. Never queries a GPU."""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F

from v10_contract import EXPERTS, TOP_K
from v10_dispatch import dispatch, group_plan, layout, qualify, tile_geometry
from v10_moe import selection


def mock_grouped(a, b, *, offs):
    """Emulate the public 2D x 3D contract. Poison ignored tail rows intentionally."""
    assert not a.is_cuda and a.ndim == 2 and b.ndim == 3 and b.stride(-2) == 1
    assert a.is_contiguous() and a.size(-1) == b.size(-2)
    assert offs.dtype == torch.int32 and offs.shape == (len(b),)
    ends = offs.tolist()
    start, chunks = 0, []
    for end, matrix in zip(ends, b, strict=True):
        assert start < end < len(a) and end % 16 == 0
        chunks.append(a[start:end] @ matrix)
        start = end
    return torch.cat([*chunks, a.new_full((len(a) - start, b.size(-1)), torch.nan)])


def oracle(x, router, bias, up, down):
    """Dense all-expert reference. Different tie implementation and no sorting of token rows."""
    logits = x @ router.T
    ids = torch.argsort(logits.detach() + bias, dim=-1, descending=True, stable=True)[:, :TOP_K]
    p = logits.gather(1, ids).softmax(-1)
    all_y = torch.stack(
        [
            F.linear(F.relu(F.linear(x, u)).square(), d)
            for u, d in zip(up.unbind(), down.unbind(), strict=True)
        ],
        1,
    )
    selected = all_y[torch.arange(len(x))[:, None], ids]
    return (TOP_K * p.unsqueeze(-1) * selected).sum(dim=1), ids, p


def proposals(x, router, bias, up, down, path, cap=None, *, trial=False):
    ids, p, _ = selection(x, router, bias)
    values, _, overflow, work = dispatch(
        x,
        ids,
        up,
        down,
        path,
        capacity=cap,
        trial=trial,
        kernel=mock_grouped if path == "grouped" else None,
    )
    return TOP_K * (p.unsqueeze(-1) * values).sum(1), ids, p, overflow, work


def problem(n, d, width, case, seed=397):
    g = torch.Generator().manual_seed(seed)
    bias = torch.zeros(EXPERTS)
    if case.startswith("dyadic"):
        # Exactly representable sums. Every selected pair has equal raw logits
        # and different output weights, so the router gradient is nonzero.
        x = torch.zeros(n, d)
        x[torch.arange(n), torch.arange(n) % 6] = 1.0
        router = torch.zeros(EXPERTS, d)
        router[torch.arange(EXPERTS), torch.arange(EXPERTS) // 2] = 0.125
        up = torch.randint(1, 4, (EXPERTS, width, d), generator=g).float() / 16
        down = torch.randint(-3, 4, (EXPERTS, d, width), generator=g).float() / 16
        dy = torch.ones(n, d) / 16
        if case == "dyadic_collapse":
            router.zero_()
            bias[3] = bias[9] = 4
    else:
        x = torch.randn(n, d, generator=g)
        router = 0.01 * torch.randn(EXPERTS, d, generator=g)
        up = torch.randn(EXPERTS, width, d, generator=g) / d**0.5
        down = torch.randn(EXPERTS, d, width, generator=g) * 0.007
        dy = torch.randn(n, d, generator=g) / (n * d) ** 0.5
        if case == "collapse":
            bias[[2, 10]] = 5
        elif case == "holes":
            bias[::2] = -6
        elif case == "biased":
            bias = torch.linspace(-0.10, 0.12, EXPERTS)
    return (
        x.requires_grad_(),
        router.requires_grad_(),
        bias,
        up.requires_grad_(),
        down.requires_grad_(),
    ), dy


def differentiate(output, args, dy):
    return (output.detach(), *torch.autograd.grad(output, (args[0], args[1], args[3], args[4]), dy))


def compare_case(args, dy, case, call, *, expect_retry=False, native=False):
    y0, ids0, p0 = oracle(*args)
    expected = differentiate(y0, args, dy)
    y, ids, p, retry, work = call(*args)
    actual = differentiate(y, args, dy)
    assert torch.equal(ids0, ids), ("wrong expert IDs", int((ids0 != ids).sum()))
    p_error = float((p0.detach() - p.detach()).abs().max())
    assert p_error <= (2e-7 if native else 0.0), ("softmax error", p_error)
    assert (ids[:, 0] != ids[:, 1]).all() and bool(retry) == expect_retry
    assert int(work) >= len(ids) * TOP_K
    counts = torch.bincount(ids.flatten(), minlength=EXPERTS)
    assert int(counts.sum()) == len(ids) * TOP_K
    assert actual[2].count_nonzero() and all(v.isfinite().all() for v in actual)
    assert all(v[counts == 0].count_nonzero() == 0 for v in actual[3:])
    if "collapse" in case:
        assert int((counts == 0).sum()) == EXPERTS - TOP_K
    errors = {
        key: float((a - b).abs().max())
        for key, a, b in zip(
            ("Y", "dX", "dW_router", "dW_up", "dW_down"), actual, expected, strict=True
        )
    }
    limit = 0.0 if case.startswith("dyadic") else 1e-5
    assert max(errors.values()) <= limit, (case, errors)
    return dict(
        case=case,
        rows=len(ids),
        d=args[0].size(1),
        width=args[3].size(1),
        errors=errors,
        probability_error=p_error,
        work=int(work),
        overflow=bool(retry),
        counts=counts.tolist(),
        router_gradient=float(actual[2].norm()),
    )


def compiled(backend):
    """Test compiled BMM forward and backward at the fixed 96-row stress shape."""

    rows = []
    for path in ("padded", "tiled"):

        def fn(x, router, bias, up, down, path=path):
            return proposals(x, router, bias, up, down, path, 96, trial=True)

        torch.compiler.reset()
        run = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
        for case in ("natural", "collapse"):
            args, dy = problem(96, 32, 16, case)
            rows.append(
                dict(path=path, **compare_case(args, dy, case, run, native=backend == "inductor"))
            )
    torch.compiler.reset()
    return dict(backend=backend, fullgraph=True, cases=rows)


def tiled_stress():
    """Compare the fixed tiled BMM to ragged linears on full-size CUDA pilot shapes."""
    results = []
    tiles, height = tile_geometry(24576)
    assert (tiles, height) == (59, 512)
    for width in (144, 576):
        for label in ("natural", "collapse"):
            args, dy = problem(12288, 512, width, label)

            def run(path):
                y, ids, p, overflow, work = proposals(*args, path=path)
                assert not bool(overflow)
                return differentiate(y, args, dy), ids, p.detach(), int(work)

            expected, ids, p, n = run("exact")
            actual, chosen, weights, work = run("tiled")
            assert torch.equal(ids, chosen) and torch.equal(p, weights)
            assert n == 24576 and work == 30208
            errors = {
                key: float((a - b).abs().max())
                for key, a, b in zip(
                    ("Y", "dX", "dW_router", "dW_up", "dW_down"), actual, expected, strict=True
                )
            }
            assert max(errors.values()) <= 1e-5, errors
            results.append(
                dict(
                    width=width,
                    case=label,
                    assignments=n,
                    rows=work,
                    padding_fraction=work / n - 1.0,
                    errors=errors,
                )
            )
    return results


def check():
    rows = []
    for n, d, width, cases in (
        (96, 32, 16, ("dyadic", "dyadic_collapse", "natural", "holes", "biased", "collapse")),
        (41, 512, 144, ("natural", "collapse")),
        (41, 512, 576, ("natural", "collapse")),
    ):
        for case in cases:
            args, dy = problem(n, d, width, case)
            for path in ("exact", "grouped", "padded", "tiled"):

                def fn(*a, path=path, n=n):
                    return proposals(*a, path=path, cap=n)

                rows.append(dict(path=path, **compare_case(args, dy, case, fn)))
            if case == "collapse":

                def retry(*a):
                    return proposals(*a, path="padded", cap=1)

                rows.append(
                    dict(
                        path="exact_on_overflow",
                        **compare_case(args, dy, case, retry, expect_retry=True),
                    )
                )

    # Verify the bound and alignment on diverse ragged groups, including the
    # actual G4 training size and adversarial all-empty leading/trailing sites.
    g = torch.Generator().manual_seed(4103)
    checked = 0
    for tokens in (1, 2, 13, 16, 17, 137, 1024, 12288):
        for collapse in (False, True):
            ids = torch.rand(tokens, EXPERTS, generator=g).topk(TOP_K).indices
            if collapse:
                ids[:] = torch.tensor([2, 8])
            counts, order, which, rank = layout(ids, EXPERTS)
            ends, pos, extent = group_plan(counts, which, rank)
            assert ends.dtype == torch.int32 and int(ends[-1]) < extent
            assert bool((ends[1:] > ends[:-1]).all() & (ends % 16 == 0).all())
            assert len(pos.unique()) == len(order) and int(pos.max()) < int(ends[-1])
            assert bool(((ends[which] > pos) & (pos >= F.pad(ends[:-1], (1, 0))[which])).all())
            checked += 1
    abi = [
        qualify("cpu", width, 257, kernel=mock_grouped, dtype=dtype)
        for width in (144, 576)
        for dtype in (torch.float32, torch.bfloat16)
    ]
    # Correct forward with broken derivatives must never qualify.
    negatives = []
    for fault in ("Y", "dX", "dW"):

        def corrupt(a, b, *, offs, fault=fault):
            if fault == "dX":
                a = a.detach() + 0.0 * a
            if fault == "dW":
                b = b.detach() + 0.0 * b
            z = mock_grouped(a, b, offs=offs)
            return z * 3 if fault == "Y" else z

        try:
            qualify("cpu", 16, 97, kernel=corrupt, dim=32, dtype=torch.float32)
        except ValueError as exc:
            assert "numerical discrepancy" in str(exc)
            negatives.append(fault)
        else:
            raise AssertionError(f"undetected {fault} failure")
    stress = tiled_stress()
    aot = compiled("aot_eager")
    return dict(
        status="PASS",
        native_cuda_executed=False,
        grouped_backend="strict CPU ABI stand-in",
        plans=checked,
        dispatch=rows,
        preflight=abi,
        rejected_faults=negatives,
        aot=aot,
        tiled_stress=stress,
        maximum=max(max(r["errors"].values()) for r in rows + aot["cases"] + stress),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(5)
    print(json.dumps(check(), indent=2, allow_nan=False))
