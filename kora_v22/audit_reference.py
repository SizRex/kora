"""Verify the frozen A5 oracle against the recorded Step 9 deployment digest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from a5_models import Model as ArchivedA5
from audit_models import BOS, SEED, V, error, fingerprint, sample, seeded_model
from v8_core import masks

ROOT = Path(__file__).resolve().parent
PAYLOAD_SHA = "5335de3be5fd0fe2baeed749e7d0fae5b3152140ad041cc139003b0b717f2b49"
STATE_SHA = "d09efae3cec37699765de90f8255e8f0236414daca0fe5494b843d4659e2c28f"
GOLDEN = [-10.000578880310059, -10.057977676391602, -9.500021934509277]


def check_sources():
    """Undo only local import aliases, the A5-only selector and the new route hook."""
    manifest = json.loads((ROOT/"a5_manifest.json").read_text(encoding="ascii"))
    combined = hashlib.sha256()
    for name, digest in manifest["members"].items():
        combined.update(name.encode())
        combined.update(bytes.fromhex(digest))
    assert combined.hexdigest() == manifest["source_sha"] == PAYLOAD_SHA
    files = ("a5_models.py", "a5_frontier.py", "v8_semantic.py", "v8_core.py")
    verified = {}
    for path in files:
        source = (ROOT/path).read_text(encoding="ascii")
        if path == "a5_models.py":
            start = source.index("# CPU oracle.")
            end = source.index("from v8_core", start)
            source = source[:start] + "from v7_contract import NAMES, select_models\n" + source[end:]
        if path == "v8_core.py":
            source = source.replace('        elif route is not None and hasattr(route, "mix_values"):\n'
                                    '            v = route.mix_values(v, value0)\n', '')
        original = path.replace("a5_", "v7_").replace("v8_", "v7_")
        source = source.replace("a5_frontier", "v7_frontier").replace("v8_", "v7_")
        verified[original] = hashlib.sha256(source.encode()).hexdigest()
        assert verified[original] == manifest["members"][original], original
    return verified


@torch.no_grad()
def outputs(m, x):
    m.eval()
    h, info = m.features(x)
    logp = m(x)[0]
    draft, = m.drafts(h, x, masks(x, None, False))
    return (h, logp, draft, info["pointer"]["alpha"], info["pointer"]["lam"],
            *(r["slots"] for r in info["semantic"].values()))


def compare(m):
    """Check all logits, hidden states, draft, routing, objective and trainable gradients."""
    hashes = check_sources()
    torch.manual_seed(SEED)
    oracle = ArchivedA5("A5_KoraV21_Combo")
    assert fingerprint(oracle) == fingerprint(m) == STATE_SHA
    x = (torch.arange(192).reshape(2, 96)*437 + 753) % V
    x[:, [0, 11, 45, 91]] = BOS
    y = (x*5+1787) % V
    expected = outputs(oracle, x)
    logp = expected[1][1, [1, 7, 92], [42, 742, 954]]
    assert error(logp, torch.tensor(GOLDEN)) <= 1e-5
    values = outputs(m, x)
    delta = max(error(a, b) for a, b in zip(values, expected, strict=True))
    assert delta == 0.
    with torch.no_grad():
        torch.manual_seed(10)
        golden = float(oracle.train()(x, y)[0])
    assert abs(golden-13.632425308227539) <= 1e-5
    x, y = sample(2, 73, 808)
    losses = []
    for model in (oracle, m):
        model.train()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(811)
        loss, _ = model(x, y)
        loss.backward()
        losses.append(float(loss.detach()))
    params = dict(m.named_parameters())
    grads = {k: error(p.grad, params[k].grad) for k, p in oracle.named_parameters()}
    assert losses[0] == losses[1] and max(grads.values()) == 0. and len(grads) == len(params)
    m.zero_grad(set_to_none=True)
    del oracle
    b4 = seeded_model("B4")
    x = (torch.arange(192).reshape(2, 96)*437 + 753) % V
    x[:, [0, 11, 45, 91]] = BOS
    b4_diff = max(error(a, b) for a, b in zip(outputs(b4, x), expected, strict=True))
    with torch.no_grad():
        torch.manual_seed(10)
        b4_loss = float(b4.train()(x, (x*5+1787) % V)[0])
    assert b4_diff == 0. and b4_loss == golden
    return dict(seed=SEED, archived_payload=PAYLOAD_SHA, verified_original_sources=hashes,
                state_sha256=STATE_SHA, logits=logp.tolist(), objective=golden,
                inference_max=delta, train_delta=abs(losses[0]-losses[1]),
                gradient_max=max(grads.values()), gradient_tensors=len(grads),
                b4_step_zero_max=b4_diff, b4_step_zero_loss_delta=abs(b4_loss-golden))
