"""Full-width CPU Inductor inference audit. A C++ compiler must be available."""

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
    "v11_fast.py",
    "v11_core.py",
    "v11_semantic.py",
    "v11_contract.py",
    "v11_frontier.py",
    "v11_models.py",
    "v11_dispatch.py",
    "v11_moe.py",
    "check_v11_native.py",
    "check_v11_grouped.py",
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

    if str(torch.__version__) != "2.14.1+cpu" or torch.cuda.is_initialized():
        raise RuntimeError("CPU only")
    from v11_core import flex_builder, full_probs, masks
    from v11_dispatch import qualify
    from check_v11_grouped import compiled as bmm_backward
    from v11_models import BOS, NAMES, Model, V

    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    sha = identity()
    results = {}
    dispatch = "tiled"
    # Bind the actual public CPU operator explicitly. No CPU result is ever
    # accepted as GPU eligibility by the model or the runtime driver.
    probe_report = qualify("cpu", 576, 12288, compile_model=True,
                           kernel=torch.nn.functional.grouped_mm, dtype=torch.bfloat16)
    assert not probe_report["native"] and len(probe_report["cases"]) == 6
    grouped = dict(api=probe_report["api"], device="cpu", public_api=True, mock_kernel=False,
                   cuda_eligible=False, dtype=probe_report["dtype"], width=probe_report["width"],
                   tokens=probe_report["tokens"], cases=probe_report["cases"])
    print("PASS CPU grouped_mm, Inductor forward/backward, six cases", flush=True)
    bmm = bmm_backward("inductor")
    print("PASS padded and tiled Inductor gradients", flush=True)
    report = ROOT / "native.json"

    def probe(model):
        def forward(x, prepared):
            h, info = model.features(x, prepared=prepared)
            prob = full_probs(model.head(h), info["pointer"])
            drafts = model.drafts(h, x, prepared)
            slots = tuple(s["slots"] for s in info["semantic"].values())
            gate = (
                info["pointer"]["lam"] if info["pointer"] is not None else h.new_zeros(h.shape[:2])
            )
            expert_ids = tuple(s["ids"] for s in info["moe"].values())
            weights = tuple(s["probs"] for s in info["semantic"].values())
            return (h, prob, gate, *drafts, *slots, *weights, *expert_ids)

        return forward

    def diff(a, b):
        return float((a.float() - b.float()).abs().max())

    for name in (NAMES[3], *NAMES[:3], NAMES[4]):
        print("Compiling", name, flush=True)
        torch.compiler.reset()
        torch.manual_seed(593)
        start = time.monotonic()
        m = Model(name).eval()
        assert m.emb.weight.device.type == "cpu"
        m.configure_dispatch(dispatch)
        with torch.no_grad():
            for block in m.layers:
                for layer in block.canon:
                    layer.weight[1:].normal_(std=0.06)
        x = torch.randint(V, (1, 1024))
        x[:, [0, 7, 62, 63, 397]] = BOS
        before = x.clone()
        before[:, :63] = (before[:, :63] + 11) % V
        after = x.clone()
        after[:, 348:] = (after[:, 348:] + 73) % V
        step = probe(m)
        pack = flex_builder(window=m.window)
        compiled = torch.compile(step, fullgraph=True, backend="inductor", dynamic=False)
        with torch.inference_mode():
            reference = step(x, masks(x, None, False))
            output = compiled(x, masks(x, None, False, pack))
            altered_past = compiled(before, masks(before, None, False, pack))
            altered_future = compiled(after, masks(after, None, False, pack))
            # A semantic read sums four (slot, probability) pairs. Compare by
            # address, while independently reporting every raw rank change.
            # Future and BOS edits below must still preserve even raw ranks.
            split = 3 + m.k
            errors = [diff(a, b) for a, b in zip(output[:split], reference[:split], strict=True)]
            membership, rank_changes, prob_error = [], [], []
            for j in range(split, split + 3):
                actual, target = output[j], reference[j]
                rank_changes.append(int((actual != target).sum()))
                slots, order = actual.sort(dim=-1)
                ref_slots, ref_order = target.sort(dim=-1)
                membership.append(int((slots != ref_slots).sum()))
                aligned = output[j + 3].gather(-1, order)
                expected = reference[j + 3].gather(-1, ref_order)
                prob_error.append(diff(aligned, expected))
            experts = max(diff(a, b) for a, b in zip(output[split+6:], reference[split+6:], strict=True))
            future = max(
                diff(a[:, :348], b[:, :348]) for a, b in zip(output, altered_future, strict=True)
            )
            cross = max(
                diff(a[:, 63:], b[:, 63:]) for a, b in zip(output, altered_past, strict=True)
            )
            item = dict(
                main_hidden=errors[0],
                distribution=errors[1],
                gate=errors[2],
                draft_hidden=errors[3 : 3 + m.k],
                semantic_slot_diff=sum(membership),
                semantic_rank_changes=rank_changes,
                semantic_membership_disagreements=membership,
                semantic_probability_max_abs=max(prob_error),
                semantic_addresses_compared=sum(output[j].numel() for j in range(split, split+3)),
                expert_id_diff=experts,
                attention="flex",
                masks=1 + int(bool(m.local_layers)),
                global_layers=[i for i in range(12) if i not in m.local_layers],
                window=m.window,
                expert_sites=len(m.sites),
                future=future,
                cross_bos=cross,
                seconds=round(time.monotonic() - start, 3),
            )
            print(name, item, flush=True)
            if (
                not all(e <= 1e-5 for e in errors)
                or sum(membership) != 0 or experts != 0 or not all(v <= 1e-5 for v in prob_error)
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
        activated_taps=True,
        dispatch=dispatch,
        grouped_mm=grouped,
        bmm_backward=bmm,
        device="cpu",
        torch=str(torch.__version__),
        source_sha=sha,
        sequence=1024,
        threads=torch.get_num_threads(),
        models={name: results[name] for name in NAMES},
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
        # Link the c10 parallel guards used by CPU FlexAttention.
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
