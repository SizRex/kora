"""Independent, byte-for-byte M1/E0 comparison, including the first optimizer update."""

from __future__ import annotations

import gc
import hashlib
import json
import sys
from pathlib import Path

import torch

from audit_models import sample
from v11_core import full_probs, masks
from v11_models import Model
from v11_optim import optimizer

REFERENCE = Path(__file__).resolve().parent / "reference"
ARCHIVE = "93e76a2a446d9c900a05ffe2ad33e8f8e23dccec9f57725d86f9ec1a27c08694"


def digest(tensors):
    h = hashlib.sha256()
    for k, x in sorted(tensors):
        if x is None:
            raise AssertionError(f"missing tensor {k}")
        t = x.detach().contiguous()
        if t.is_floating_point() and not torch.isfinite(t).all():
            raise AssertionError(f"nonfinite tensor {k}")
        h.update(f"{k}:{t.dtype}:{tuple(t.shape)};".encode("ascii"))
        h.update(memoryview(t.numpy()).cast("B"))
    return h.hexdigest()


def archived():
    manifest = json.loads((REFERENCE / "archive.json").read_text())["moe"]
    assert manifest["sha256"] == ARCHIVE
    for name, sha in manifest["files"].items():
        assert hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest() == sha
    sys.path.insert(0, str(REFERENCE))
    try:
        import v10_models
        import v10_optim
        import v10_core

        for name in manifest["files"]:
            if name == "v10_cache.py":
                continue
            assert Path(sys.modules[name[:-3]].__file__).resolve() == REFERENCE / name
        return v10_models.Model, v10_optim.optimizer, v10_core.full_probs, v10_core.masks
    finally:
        sys.path.pop(0)


def exercise(constructor, make_opt, probabilities, prepare, name, seed, length, *, step):
    torch.manual_seed(seed)
    m = constructor(name)
    x, y = sample(1, length, seed + 11)
    y[:, 27::89] = -100
    state = digest(m.state_dict().items())
    with torch.inference_mode():
        m.eval()
        prepared = prepare(x, None, False)
        hidden, info = m.features(x, prepared=prepared, stable_decode=True)
        scores = m.head(hidden)
        draft = m.head(m.drafts(hidden, x, prepared)[0])
        probs = probabilities(scores, info["pointer"])
        routing = {k: v["ids"] for k, v in info["moe"].items()}
        routing.update({"slots" + k: v["slots"] for k, v in info["semantic"].items()})
        evidence = {
            "initial_state": state,
            "init_entries": len(m.state_dict()),
            "hidden": digest([("h", hidden)]),
            "logits": digest([("logits", scores)]),
            "draft_logits": digest([("draft", draft)]),
            "probabilities": digest([("mixture", probs)]),
            "routes_and_semantic_slots": digest(routing.items()),
        }
    del info, scores, draft, hidden, probs, routing, prepared
    m.train()
    torch.manual_seed(seed + 317)
    loss, info = m(x, y)
    loss.backward()
    evidence["loss"] = float(loss.detach())
    evidence["loss_parts"] = info["loss_parts"].tolist()
    evidence["gradient_tensors"] = len(list(m.parameters()))
    evidence["gradients"] = digest((k, v.grad) for k, v in m.named_parameters())
    if step:
        opt = make_opt(m, torch.device("cpu"))
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        m.after_optimizer_step(info, (y >= 0) & (y != m.c.vocab))
        evidence["updated_state"] = digest(m.state_dict().items())
    return evidence


def check():
    source = archived()
    rows = []
    for seed, length, step in ((4829, 1024, True), (9059, 137, False)):
        ref = exercise(*source, "M1_MoE_107M_A60M", seed, length, step=step)
        gc.collect()
        new = exercise(Model, optimizer, full_probs, masks, "E0", seed, length, step=step)
        assert ref == new, {key: (ref[key], new[key]) for key in ref if ref[key] != new[key]}
        rows.append(dict(seed=seed, length=length, bit_exact=True, common_fingerprints=ref))
        gc.collect()
    return dict(archive_sha256=ARCHIVE, reference="M1_MoE_107M_A60M",
                contender="E0_MoE_Control", comparison="SHA-256 of raw dtype, shape and tensor bytes",
                cases=rows, init_max_abs=0.0, logits_max_abs=0.0, gradients_max_abs=0.0)
