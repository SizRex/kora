"""Supplementary full-size FlexAttention training graph on PyTorch 2.8 CPU.

The 2.14.1 CPU public FlexAttention implementation rejects differentiable
inputs. The main release separately tests 2.14.1 native Inductor inference
and AOTAutograd SDPA training. This test exercises the Flex backward too.
"""

from __future__ import annotations

import gc
import hashlib
import json
import tempfile
from pathlib import Path

from check_v11_cpu import ROOT, BLOCKED, environment

SOURCES = ("check_v11_flex28.py", "audit_models.py", "pilot_v11_kora_v3_moe_freeze.py",
           "v11_core.py", "v11_fast.py", "v11_frontier.py", "v11_contract.py",
           "v11_semantic.py", "v11_dispatch.py", "v11_models.py", "v11_moe.py")


def identity():
    h = hashlib.sha256()
    for path in SOURCES:
        h.update(path.encode())
        h.update((ROOT / path).read_bytes())
    return h.hexdigest()


def window_backward():
    """Compare both compiled Flex adjoints to a single-query dense attention oracle."""
    import torch
    from v11_core import BOS, flex_builder, masks

    torch.manual_seed(8914)
    t, query = 1024, 700
    x = torch.ones(1, t, dtype=torch.long)
    x[:, [0, 127, 900]] = BOS
    pack = flex_builder(backend="eager", window=256)
    _, blocks = masks(x, None, False, pack)
    q, k, v = inputs = tuple(torch.randn(1, h, t, 64, requires_grad=True) for h in (8, 4, 4))

    def pair(q, k, v, masks):
        return masks.attend(q, k, v), masks.local.attend(q, k, v)

    compiled = torch.compile(pair, backend="aot_eager", fullgraph=True, dynamic=False)
    global_result, local_result = compiled(*inputs, blocks)
    report = {}
    dy = torch.randn(1, 8, 1, 64)
    for label, output, start in (("global", global_result, 127), ("local", local_result, query-255)):
        actual = output[:, :, query:query+1]
        grad = torch.autograd.grad(actual, inputs, dy, retain_graph=True)
        source = k[:, :, start:query+1].repeat_interleave(2, 1)
        value = v[:, :, start:query+1].repeat_interleave(2, 1)
        att = ((q[:, :, query:query+1] @ source.mT) / 8).softmax(-1)
        oracle = att @ value
        exact = torch.autograd.grad(oracle, inputs, dy)
        deltas = [float((a.detach() - b.detach()).abs().max())
                  for a, b in zip((actual, *grad), (oracle, *exact), strict=True)]
        for g in grad[1:]:
            assert g[:, :, :start].count_nonzero() == g[:, :, query+1:].count_nonzero() == 0
            assert g[:, :, start].count_nonzero() and g[:, :, query].count_nonzero()
        assert max(deltas) <= 1e-5, (label, deltas)
        report[label] = dict(query=query, first_key=start, last_key=query, valid_keys=query+1-start,
                             errors=dict(zip(("output", "dQ", "dK", "dV"), deltas, strict=True)),
                             excluded_gradient=0.0, left_edge_live=True)
    torch.compiler.reset()
    return report


def run():
    import torch

    if str(torch.__version__) != "2.8.0+cpu" or torch.cuda.is_initialized():
        raise RuntimeError("use the separate 2.8.0+cpu environment")
    from audit_models import compiler_checks, seeded_model
    from v11_contract import NAMES

    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    sha = identity()
    records = {}
    boundary = window_backward()
    print("GQA edge gradients", boundary, flush=True)
    for name in NAMES:
        model = seeded_model(name)
        records[name] = compiler_checks(model, length=1024, flex=True)
        print(name, records[name], flush=True)
        del model
        gc.collect()
    assert sha == identity() and not BLOCKED and not torch.cuda.is_initialized()
    report = dict(status="PASS", source_sha=sha, torch=str(torch.__version__), device="cpu",
                  scope="full-width full-context FlexAttention AOTAutograd forward and backward",
                  backend="aot_eager", dispatch="tiled", window_adjoint=boundary, models=records)
    dest = ROOT / "flex28.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="ascii", newline="\n")
    tmp.replace(dest)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    with tempfile.TemporaryDirectory(prefix=".flex28-", dir=ROOT, ignore_cleanup_errors=True) as tmp:
        environment(Path(tmp), 5)
        run()
