"""Optional PyTorch 2.14 CPU audit of the actual AuxRequest API.

This wheel limits CPU FlexAttention to inference. Validate the public forward
outputs, the post-attention sink gradient, and a separate end-to-end dense
backward. Use the pinned 2.8 CPU wheel for the four-gradient Flex oracle.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = (
    "v9_core.py",
    "v9_sink.py",
    "v9_frontier.py",
    "v9_semantic.py",
    "v9_models.py",
    "pilot_v9_kora_v23.py",
    "check_v9_aux.py",
)


def identity():
    h = hashlib.sha256()
    for name in SOURCES:
        h.update(name.encode())
        h.update((ROOT / name).read_bytes())
    return h.hexdigest()


def verify():
    import torch

    from pilot_v9_kora_v23 import training_graph
    from v9_core import document_mask, flex_builder, masks
    from v9_models import BOS, Model, V
    from v9_sink import attenuate, explicit_oracle, flex_lse_api

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    if torch.version.cuda is not None or not str(torch.__version__).startswith("2.14."):
        raise RuntimeError("run in a separate PyTorch 2.14 CPU environment")
    assert flex_lse_api()[0] == "return_aux"
    digest = identity()
    torch.manual_seed(4966)
    records = []
    for dtype in (torch.float32, torch.bfloat16):
        pack = flex_builder(backend="aot_eager", with_sink=True)
        for t in (137, 1024):
            q = torch.randn(1, t, 8, 64).transpose(1, 2).to(dtype)
            k, v = [z.transpose(1, 2) for z in torch.randn(1, t, 2, 4, 64).to(dtype).unbind(2)]
            s = torch.linspace(-1.0, 4.0, 8).requires_grad_()
            grad = torch.randn_like(q)
            for layout, doc in (
                ("packed", torch.arange(t)[None].int() // 35),
                ("single", torch.zeros(1, t, dtype=torch.int32)),
            ):
                legal = document_mask(doc)
                oracle, z = explicit_oracle(q, k, v, s, legal)
                ref = torch.autograd.grad(oracle, s, grad.double())[0]
                with torch.no_grad():
                    a, lse = pack(doc).with_lse(q, k, v)
                y = attenuate(a, lse, s)
                ds = torch.autograd.grad(y, s, grad)[0]
                assert torch.isfinite(ds).all() and ds.abs().sum() > 0.0
                metrics = {}
                for name, got, wanted in (("Y", y, oracle), ("LSE", lse, z), ("dSink", ds, ref)):
                    diff = got.detach().double() - wanted.detach().double()
                    rel = float(diff.norm() / wanted.detach().double().norm())
                    metrics[name] = dict(max_abs=float(diff.abs().max()), relative_l2=rel)
                    assert rel < (1e-5 if dtype == torch.float32 else 0.02), metrics
                print(t, dtype, layout, metrics, flush=True)
                records.append(dict(context=t, dtype=str(dtype), layout=layout, errors=metrics))
                del oracle, z, ref, a, lse, y, ds

    torch.compiler.reset()
    torch.manual_seed(4829)
    m = Model("C1").train()
    step = training_graph(m)
    run = torch.compile(step, backend="aot_eager", dynamic=False, fullgraph=True)
    x, y = (torch.randint(V, (1, 137)) for _ in range(2))
    x[:, [0, 17, 18, 70, 126]] = BOS
    torch.manual_seed(993)
    loss, _, _ = run(x, y, masks(x, None, None))
    loss.backward()
    assert torch.isfinite(loss) and all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )
    assert all(b.sink.grad.abs().sum() > 0.0 for b in m.layers)
    assert identity() == digest and not torch.cuda.is_initialized()
    return dict(
        status="PASS",
        torch=str(torch.__version__),
        device="cpu",
        source_sha=digest,
        api="return_aux",
        backend="aot_eager",
        fullgraph=True,
        cases=records,
        flex_checked=["Y", "LSE", "dSink"],
        flex_qkv_backward=False,
        reason="The PyTorch 2.14 CPU FlexAttention device check rejects gradient-bearing Q/K/V.",
        dense_c1=dict(
            context=137, loss=float(loss.detach()), all_gradients_finite=True, sink_layers=12
        ),
        cuda_executed=False,
    )


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    sys.dont_write_bytecode = True

    def offline(event, args):
        if (event.startswith("socket.") and event != "socket.gethostname") or event.startswith(
            ("subprocess.", "os.spawn", "os.exec", "os.startfile", "os.system", "os.fork")
        ):
            raise PermissionError("offline CPU check")

    with tempfile.TemporaryDirectory(
        prefix=".modern-", dir=ROOT, ignore_cleanup_errors=True
    ) as scratch:
        os.environ.update(
            CUDA_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
            TEMP=scratch,
            TMP=scratch,
            TMPDIR=scratch,
            MPLCONFIGDIR=str(Path(scratch) / "mpl"),
            TORCHINDUCTOR_CACHE_DIR=str(Path(scratch) / "inductor"),
        )
        tempfile.tempdir = scratch
        sys.addaudithook(offline)
        evidence = verify()
        path = ROOT / "aux_api.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="ascii")
        tmp.replace(path)
        print("PASS PyTorch 2.14 CPU AuxRequest and full dense C1 backward", flush=True)


if __name__ == "__main__":
    main()
