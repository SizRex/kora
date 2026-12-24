"""Sealed C5 comparison. The executable reference is independent of every v10 module."""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import torch

from audit_models import DEVICE, fingerprint, sample, seeded_model
from v10_core import masks
from v10_optim import optimizer

ARCHIVE = "be153540b21b7d759cff27274cb13a38c93d303583c83451517dc26be420f695"
C5_STATE = "9e9a5d4cc7bbbf527d678a46ffbd2c355cb5b80a40cf42053dd6fb77ddb87bfe"
ROOT = Path(__file__).resolve().parent / "reference"


def load_reference():
    meta = json.loads((ROOT / "archive.json").read_text(encoding="ascii"))
    payload = meta["payload"]
    h = hashlib.sha256()
    verified = []
    for name, digest in payload.items():
        path = ROOT / name
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
            verified.append(name)
        h.update(name.encode())
        h.update(bytes.fromhex(digest))
    assert h.hexdigest() == meta["source_sha"] == ARCHIVE
    assert len(verified) == 8 and len(payload) == 14
    sys.path.insert(0, str(ROOT))
    try:
        archived = importlib.import_module("v9_models")
        old_optim = importlib.import_module("v9_optim")
        for name in verified:
            module = importlib.import_module(name[:-3])
            assert Path(module.__file__).resolve() == (ROOT / name).resolve()
    finally:
        sys.path.pop(0)
    return archived, old_optim, verified


def exact(a, b, label):
    assert a.dtype == b.dtype and a.shape == b.shape, label
    assert torch.equal(a.detach().reshape(-1).view(torch.uint8),
                       b.detach().reshape(-1).view(torch.uint8)), label


def audit():
    archived, old_optim, modules = load_reference()
    old = archived.Model
    torch.manual_seed(4829)
    ref = old("C5_NorMuon_CWD")
    new = seeded_model("D0")
    assert fingerprint(new) == fingerprint(ref) == C5_STATE
    assert list(new.state_dict()) == list(ref.state_dict())
    for name, value in ref.state_dict().items():
        exact(new.state_dict()[name], value, name)
    outputs = {}
    with torch.inference_mode():
        for batch, n in ((2, 137), (1, 1024)):
            x, _ = sample(batch, n, seed=277 + n)
            saved = []
            for m, build in ((ref, archived.masks), (new, masks)):
                m.eval()
                h, info = m.features(x)
                draft = m.drafts(h, x, build(x, None, False))[0]
                logp = m(x)[0]
                saved.append((h, m.head(h), draft, m.head(draft), logp, info["pointer"]["alpha"],
                              *(row["slots"] for row in info["semantic"].values())))
            for i, (a, b) in enumerate(zip(*saved, strict=True)):
                exact(a, b, f"output {i}")
            outputs[str(n)] = dict(batch=batch, main_and_draft_logits=0.0, log_probs=0.0,
                                    hidden=0.0, copy=0.0, slots=0,
                                    logits_sha256=hashlib.sha256(saved[0][1].numpy().tobytes()).hexdigest())
            del saved
    # Match dropout draws and gradient accumulation order, including both
    # checkpointed uses of the tied vocabulary head and both Engram tables.
    x, y = sample(1, 1024, 812)
    values = []
    for m in (ref, new):
        torch.manual_seed(8401)
        loss, info = m.train()(x, y)
        loss.backward()
        values.append(loss.detach())
        m.after_optimizer_step(info, y >= 0)
    exact(*values, "training loss")
    grad_digest = hashlib.sha256()
    for (name, p), (key, q) in zip(ref.named_parameters(), new.named_parameters(), strict=True):
        assert name == key and p.grad is not None and q.grad is not None
        exact(p.grad, q.grad, name + " gradient")
        grad_digest.update(name.encode())
        grad_digest.update(q.grad.numpy().tobytes())
    for m, build in ((ref, old_optim.optimizer), (new, optimizer)):
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt = build(m, DEVICE)
        opt.step()
        del opt
    post = fingerprint(ref)
    assert post == fingerprint(new)
    return dict(archive_sha=ARCHIVE, verified_modules=modules, payload_size=14,
                seed=4829, init_sha=C5_STATE, initial_max=0.0, outputs=outputs,
                logits_max=0.0, gradient_max=0.0, tensors=sum(1 for _ in ref.parameters()),
                gradient_sha256=grad_digest.hexdigest(), loss=float(values[0]), loss_max=0.0,
                optimizer_step_max=0.0, after_update_sha256=post, bit_exact=True,
                context=1024, batch=1)
