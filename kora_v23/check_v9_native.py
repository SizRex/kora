"""Optional native CPU Inductor inference audit. A C++ compiler must be available."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = (
    "v9_core.py",
    "v9_semantic.py",
    "v9_contract.py",
    "v9_frontier.py",
    "v9_models.py",
    "v9_sink.py",
    "check_v9_native.py",
    "native_cpu.cmd",
)


def identity():
    h = hashlib.sha256()
    for name in SOURCES:
        h.update(name.encode())
        h.update((ROOT / name).read_bytes())
    return h.hexdigest()


def run():
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU only")
    from v9_core import flex_builder, full_probs, masks
    from v9_models import BOS, NAMES, Model, V

    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    sha = identity()
    results = {}
    report = ROOT / "native.json"

    def probe(model):
        def forward(x, prepared):
            h, info = model.features(x, prepared=prepared)
            prob = full_probs(model.head(h), info["pointer"])
            drafts = model.drafts(h, x, prepared)
            slots = tuple(s["slots"] for s in info["semantic"].values())
            gate = info["pointer"]["lam"] if info["pointer"] is not None else h.new_zeros(h.shape[:2])
            return (h, prob, gate, *drafts, *slots)

        return forward

    def diff(a, b):
        return float((a.float() - b.float()).abs().max())

    for name in NAMES:
        torch.compiler.reset()
        torch.manual_seed(593)
        start = time.monotonic()
        m = Model(name).eval()
        assert m.emb.weight.device.type == "cpu"
        with torch.no_grad():
            for block in m.layers:
                if m.has_sink:
                    block.sink.copy_(torch.linspace(-1.0, 4.0, 8))
                if m.canon:
                    for layer in block.canon:
                        layer.weight[1:].normal_(std=0.06)
            if m.unet:
                for i, gate in enumerate(m.skip_gates):
                    gate.copy_(torch.linspace(-0.08, 0.08, m.streams) * (i + 1) / 6.0)
                for route in m.depth.values():
                    route.value_slope.copy_(torch.linspace(-0.25, 0.25, m.c.kv))
        x = torch.randint(V, (1, 128))
        x[:, [0, 7, 62, 63, 91]] = BOS
        before = x.clone()
        before[:, :63] = (before[:, :63] + 11) % V
        after = x.clone()
        after[:, 53:] = (after[:, 53:] + 73) % V
        step = probe(m)
        # PyTorch 2.8 CPU Inductor cannot lower Flex with LSE. Compile the
        # dense factorization for C1 and test Flex gradients under AOTAutograd.
        pack = None if m.has_sink else flex_builder()
        compiled = torch.compile(step, fullgraph=True, backend="inductor", dynamic=False)
        with torch.inference_mode():
            reference = step(x, masks(x, None, False))
            output = compiled(x, masks(x, None, False, pack))
            altered_past = compiled(before, masks(before, None, False, pack))
            altered_future = compiled(after, masks(after, None, False, pack))
            errors = [diff(a, b) for a, b in zip(output, reference, strict=True)]
            future = max(
                diff(a[:, :53], b[:, :53]) for a, b in zip(output, altered_future, strict=True)
            )
            cross = max(diff(a[:, 63:], b[:, 63:]) for a, b in zip(output, altered_past, strict=True))
            item = dict(
                main_hidden=errors[0],
                distribution=errors[1],
                gate=errors[2],
                draft_hidden=errors[3 : 3 + m.k],
                slot_diff=max(errors[3 + m.k :], default=0.0),
                attention="dense_sink" if m.has_sink else "flex",
                future=future,
                cross_bos=cross,
                seconds=round(time.monotonic() - start, 3),
            )
            print(name, item, flush=True)
            if (
                not all(e <= 1e-5 for e in errors)
                or item["slot_diff"] != 0
                or future != 0.0
                or cross != 0.0
            ):
                raise AssertionError((name, item))
            results[name] = item
        del reference, output, altered_past, altered_future, compiled, step, m
    if identity() != sha:
        raise RuntimeError("model sources changed during native audit")
    out = dict(
        status="PASS",
        backend="inductor",
        fullgraph=True,
        mode="inference",
        activated_skips=True,
        device="cpu",
        torch=str(torch.__version__),
        source_sha=sha,
        sequence=128,
        threads=torch.get_num_threads(),
        models=results,
    )
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="ascii")
    tmp.replace(report)


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    sys.dont_write_bytecode = True
    os.chdir(ROOT)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        OMP_NUM_THREADS="5",
        MKL_NUM_THREADS="5",
        OMP_THREAD_LIMIT="5",
        TORCHINDUCTOR_COMPILE_THREADS="1",
        TORCHINDUCTOR_CPP_THREADS="4",
    )
    if os.name == "nt":
        # The CPU FlexAttention kernel uses c10 parallel guards on PyTorch 2.8.
        os.environ["_LINK_"] = "c10.lib"
        # Keep any native compiler fault local to the command-line process.
        import ctypes

        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)

    def offline(event, args):
        if event.startswith("socket.") and event != "socket.gethostname":
            raise PermissionError("offline native test")
        if event == "subprocess.Popen" and "colab" in str(args[:2]).lower():
            raise PermissionError("no cloud CLI in native tests")

    sys.addaudithook(offline)
    with tempfile.TemporaryDirectory(
        prefix=".native-", dir=ROOT, ignore_cleanup_errors=True
    ) as scratch:
        os.environ.update(TEMP=scratch, TMP=scratch, TMPDIR=scratch)
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path(scratch) / "inductor"))
        tempfile.tempdir = scratch
        run()


if __name__ == "__main__":
    main()
