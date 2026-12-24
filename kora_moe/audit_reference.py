"""Check the frozen release fingerprint without importing any previous release."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "6d251a5a5efc2376f4ec832e0eee83e8aa51e5c84d8730d58e8850d2757e70d3"


def fingerprint_tensor(x):
    a = x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(a.tobytes()).hexdigest()


def state_fingerprint(model):
    h = hashlib.sha256()
    per_key = {}
    for key, tensor in model.state_dict().items():
        value = fingerprint_tensor(tensor)
        per_key[key] = value
        h.update(f"{key} {tensor.dtype} {list(tensor.shape)} {value}\n".encode("ascii"))
    return h.hexdigest(), per_key


def samples(build, masks, seed):
    """Use a single CPU thread and the unrounded FP32 inference path."""
    torch.manual_seed(seed)
    model = build().eval()
    state, tensors = state_fingerprint(model)
    g = torch.Generator().manual_seed(seed + 711)
    ids = torch.randint(0, 16384, (1, 73), generator=g)
    ids[:, [0, 17, 18, 53]] = 16384
    ids[:, 43:49] = ids[:, 27:33]
    with torch.no_grad():
        h, info = model.features(ids, stable_decode=True)
        logp, _ = model(ids)
        logits = model.head(h)
        draft = model.head(model.drafts(h, ids, masks(ids, None, False))[0])
        slots = torch.stack([x["slots"] for x in info["semantic"].values()])
    train_x = torch.cat((ids, ids.roll(4, dims=1)), 0)
    train_y = train_x.roll(-1, dims=1)
    train_y[:, -1] = -100
    with torch.no_grad():
        torch.manual_seed(seed + 321)
        value, aux = model.train()(train_x, train_y)
    return dict(
        seed=seed,
        state_sha256=state,
        tensors=tensors,
        inputs=ids.tolist(),
        hidden=fingerprint_tensor(h),
        logits=fingerprint_tensor(logits),
        log_probabilities=fingerprint_tensor(logp),
        draft_logits=fingerprint_tensor(draft),
        slots=fingerprint_tensor(slots),
        training_loss=float(value),
        training_parts=aux["loss_parts"].tolist(),
        params=sum(p.numel() for p in model.parameters()),
    )


def check():
    from v10_core import masks
    from v10_models import Model

    manifest = json.loads((ROOT / "b3_manifest.json").read_text(encoding="ascii"))
    assert manifest["archive_sha256"] == ARCHIVE_SHA256
    assert manifest["model"] == "B3_ReLU2_FFN"
    assert [r["seed"] for r in manifest["samples"]] == [4829, 9059]
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        checks = []
        with torch.random.fork_rng(devices=[]):
            for expected in manifest["samples"]:
                actual = samples(lambda: Model("M0"), masks, expected["seed"])
                mismatch = [k for k in expected if actual.get(k) != expected[k]]
                assert actual == expected, ("B3 fingerprint mismatch", mismatch, torch.__version__)
                assert expected["params"] == 60_310_672
                checks.append(
                    dict(
                        seed=expected["seed"],
                        state_sha256=actual["state_sha256"],
                        state_tensors=len(actual["tensors"]),
                        logits_sha256=actual["logits"],
                        exact=True,
                        draft_exact=True,
                        train_objective_exact=True,
                    )
                )
        return dict(archive_sha256=ARCHIVE_SHA256, samples=checks, source=manifest["model"])
    finally:
        torch.set_num_threads(old)
