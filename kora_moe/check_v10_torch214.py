"""Exercise the actual PyTorch 2.14.1 CPU grouped_mm API on the arena shapes."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from check_v10_cpu import BLOCKED, environment

ROOT = Path(__file__).resolve().parent
from v10_contract import PAYLOAD

SOURCES = (*PAYLOAD, "check_v10_grouped.py", "check_v10_torch214.py", "audit_models.py")


def identity():
    h = hashlib.sha256()
    for name in SOURCES:
        h.update(name.encode())
        h.update((ROOT / name).read_bytes())
    return h.hexdigest()


def integration_checks():
    """Inject the real CPU operation for testing only. G4 eligibility remains disabled."""
    import gc
    import math
    from unittest.mock import patch

    import torch
    import torch.nn.functional as F

    import v10_moe
    from audit_models import sample
    from pilot_v10_kora_moe import training_graph
    from v10_core import BOS, masks
    from v10_dispatch import dispatch
    from v10_models import Model

    def mixed_kernel(a, b, *, offs):
        return F.grouped_mm(a.bfloat16(), b.bfloat16(), offs=offs)

    def invoke(x, ids, up, down, path, **kwargs):
        assert path == "exact" and x.device.type == "cpu"
        return dispatch(x, ids, up, down, "grouped", kernel=F.grouped_mm)

    def invoke_bf16(x, ids, up, down, path, **kwargs):
        assert path == "exact" and x.device.type == "cpu"
        return dispatch(x, ids, up, down, "grouped", kernel=mixed_kernel)

    def evaluate(model, fn, args, mixed):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
            loss, slots, _, routes = fn(*args)
        loss.backward()
        gradients = {k: p.grad.clone() for k, p in model.named_parameters()}
        assert all(g.isfinite().all() for g in gradients.values())
        return float(loss.detach()), slots, routes[:, :12], gradients

    def compare(a, b, mixed):
        assert a[3].keys() == b[3].keys()
        peak = energy = delta = 0.0
        for key, x in a[3].items():
            diff = (x - b[3][key]).abs()
            peak = max(peak, float(diff.max()))
            energy += float(x.norm()) ** 2
            delta += float(diff.norm()) ** 2
        rel = math.sqrt(delta / energy)
        assert torch.equal(a[2], b[2]) and all(torch.equal(v, b[1][k]) for k, v in a[1].items())
        assert abs(a[0] - b[0]) < 1e-5
        assert rel <= 0.02 if mixed else peak <= 1e-5, (peak, rel)
        return dict(
            loss_abs=abs(a[0] - b[0]),
            gradient_max_abs=peak,
            gradient_relative_l2=rel,
            trainable_tensors=len(a[3]),
            counts_and_slots_match=True,
        )

    results = {}
    for name in ("M1", "M2", "M0"):
        torch.manual_seed(4829)
        m = Model(name).train()
        x, y = sample(2, 137, 932)
        y[0, 16::8] = -100
        x[0, 31] = BOS
        y[0, 28] = BOS
        args = (x, y, masks(x, None, False), (torch.rand(2, 1, 1), torch.rand(x.shape)))
        step = training_graph(m)
        tracked = {}
        if m.sites:
            m.configure_dispatch("all")
            oracle = evaluate(m, step, args, False)
            m.configure_dispatch("exact")
            with patch.object(v10_moe, "dispatch", invoke):
                grouped = evaluate(m, step, args, False)
            tracked["fp32_grouped_vs_all"] = compare(oracle, grouped, False)
            del oracle, grouped
        with patch.object(v10_moe, "dispatch", invoke_bf16):
            eager = evaluate(m, step, args, True)
            compiled = torch.compile(step, fullgraph=True, dynamic=False, backend="aot_eager")
            aot = evaluate(m, compiled, args, True)
        tracked["bf16_eager_vs_compiled"] = compare(eager, aot, True)
        del eager, compiled
        torch.compiler.reset()
        gc.collect()
        if m.sites:
            m.configure_dispatch("tiled")
            compiled = torch.compile(step, fullgraph=True, dynamic=False, backend="aot_eager")
            tiled = evaluate(m, compiled, args, True)
            tracked["bf16_compiled_grouped_vs_tiled"] = compare(aot, tiled, True)
            del compiled, tiled
        results[m.name] = tracked
        print(f"PASS full CPU model {m.name}, mixed-precision cross-check", flush=True)
        del step, m, aot
        torch.compiler.reset()
        gc.collect()
    return results


def run():
    import torch
    import torch.nn.functional as F

    from check_v10_grouped import compare_case, differentiate, problem
    from v10_dispatch import dispatch, error_stats, qualify
    from v10_moe import selection

    if not str(torch.__version__).startswith("2.14.1+cpu") or torch.cuda.is_initialized():
        raise RuntimeError("run in the PyTorch 2.14.1+cpu environment")
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    sha = identity()
    records, checks = [], []

    def step(x, router, bias, up, down):
        ids, p, _ = selection(x, router, bias)
        y, _, overflow, work = dispatch(x, ids, up, down, "grouped", kernel=F.grouped_mm)
        return 2 * (y * p.unsqueeze(-1)).sum(1), ids, p, overflow, work

    def public_bf16(a, b, *, offs):
        return F.grouped_mm(a.bfloat16(), b.bfloat16(), offs=offs)

    def mixed_step(x, router, bias, up, down):
        ids, p, _ = selection(x, router, bias)
        y, _, overflow, work = dispatch(x, ids, up, down, "grouped", kernel=public_bf16)
        return 2 * (y.float() * p.unsqueeze(-1)).sum(1), ids, p, overflow, work

    def mixed_oracle(x, router, bias, up, down):
        logits = F.linear(x, router)
        ids = torch.argsort(logits.detach() + bias, dim=-1, descending=True, stable=True)[:, :2]
        p = logits.gather(1, ids).softmax(-1)
        all_y = torch.stack(
            [
                F.linear(F.relu(F.linear(x.bfloat16(), u.bfloat16())).square(), d.bfloat16())
                for u, d in zip(up.unbind(), down.unbind(), strict=True)
            ],
            1,
        )
        y = all_y[torch.arange(len(x))[:, None], ids]
        return 2 * (y.float() * p.unsqueeze(-1)).sum(1), ids, p

    for width in (144, 576):
        for dtype in (torch.float32, torch.bfloat16):
            # Supplying the public CPU API explicitly cannot grant G4 eligibility.
            q = qualify("cpu", width, 12288, kernel=F.grouped_mm, dtype=dtype)
            assert q["device"] == "cpu" and not q["native"]
            limit = 1e-5 if dtype == torch.float32 else 0.02
            peak = max(x["relative_l2"] for case in q["cases"] for x in case["errors"].values())
            if not peak <= limit:
                raise AssertionError((width, dtype, peak))
            records.append(
                dict(
                    width=width,
                    dtype=str(dtype),
                    tokens=q["tokens"],
                    cases=q["cases"],
                    max_relative_l2=peak,
                )
            )
            print(f"PASS public CPU grouped_mm width={width}, {dtype}, max relative L2={peak:.4g}")
        torch.compiler.reset()
        compiled = torch.compile(mixed_step, fullgraph=True, dynamic=False, backend="aot_eager")
        for label in ("natural", "collapse", "holes"):
            args, dy = problem(97, 512, width, label)
            item = compare_case(args, dy, label, step)
            checks.append(dict(backend="eager", dtype="torch.float32", **item))
            y0, ids0, p0 = mixed_oracle(*args)
            expected = differentiate(y0, args, dy)
            for backend, call in (("eager", mixed_step), ("aot_eager", compiled)):
                y, ids, p, overflow, work = call(*args)
                actual = differentiate(y, args, dy)
                assert not bool(overflow) and torch.equal(ids, ids0) and torch.equal(p, p0)
                assert actual[2].count_nonzero() and int(work) >= 194
                errors = {
                    k: error_stats(a, b)
                    for k, a, b in zip(
                        ("Y", "dX", "dW_router", "dW_up", "dW_down"), actual, expected, strict=True
                    )
                }
                checks.append(
                    dict(
                        backend=backend,
                        dtype="torch.bfloat16",
                        width=width,
                        case=label,
                        errors={k: v["max_abs"] for k, v in errors.items()},
                        relative_l2={k: v["relative_l2"] for k, v in errors.items()},
                    )
                )
        print(f"PASS eager and AOTAutograd routed CPU gradients width={width}")
        torch.compiler.reset()

    integrated = integration_checks()
    assert identity() == sha and not torch.cuda.is_initialized() and not BLOCKED
    report = dict(
        status="PASS",
        api="torch.nn.functional.grouped_mm",
        device="cpu",
        torch=str(torch.__version__),
        source_sha=sha,
        cuda_executed=False,
        g4_qualified=False,
        public_api=True,
        mock_kernel=False,
        fullgraph=True,
        full_batch=records,
        integration=integrated,
        routed=checks,
        max_abs=max(max(q["errors"].values()) for q in checks),
    )
    path = ROOT / "torch214.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="ascii")
    tmp.replace(path)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    with tempfile.TemporaryDirectory(
        prefix=".torch214-", dir=ROOT, ignore_cleanup_errors=True
    ) as d:
        environment(Path(d), 5)
        run()
