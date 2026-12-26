"""CPU-only production writer, Stage 2 update, sidecar and speculative execution checks."""
from __future__ import annotations

import contextlib
import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import export_kora_v27 as kora
from phase2_http import http_check


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def train_fixture(folder, steps=32):
    """Use the production training entry point on a small, owned ASCII fixture."""
    from posttrain_common import seed_all, load_policy
    from config_510m import mini_510m, SPECIAL
    from model_510m import Kora510M
    from checkpoint_510m import export_model
    from dataset_manifest import EVALUATION
    import stage2_koraflash_mtp as stage2

    folder.mkdir(exist_ok=True, parents=True)
    vocab = folder / "mini.json"
    vocab.write_text(json.dumps(dict(format="mini-ascii-v1", special=list(SPECIAL))), encoding="utf-8")
    held = folder / "held"
    held.mkdir()
    for name in (*EVALUATION, "natural"):
        row = dict(text=f"Reserved offline fixture for {name}.")
        if name == "natural":
            row["license"] = "MIT"
        (held / (name+".jsonl")).write_text(json.dumps(row)+"\n", encoding="utf-8")
    texts = ["abc"*23, "red blue "*7, "A little rain at dawn. The road is still wet.",
             "Counting taps three at a time: one two three one two three."]
    for name, examples in (("train", texts), ("validation", ["Amber silver amber silver."])):
        rows = [dict(text=text, source="owned-MIT", license="MIT", split=name) for text in examples]
        (folder / (name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    seed_all(4829)
    model = Kora510M(replace(mini_510m(), context=320)).eval()
    with torch.no_grad():
        for layer in model.layers:
            for conv in layer.canon:
                conv.weight[1:].normal_(0, .09)
        model.pointer.head_ctrl.weight.normal_(0, .012)
        model.pointer.u_cmp.normal_(0, .1)
        model.pointer.w_sharp.normal_(0, .08)
        model.backout_lam.normal_(0, .08)
    export_model(folder / "base", model, kora.file_sha(vocab), 0, "mini")
    args = stage2.parser().parse_args([
        "--init", str(folder / "base"), "--out", str(folder / "stage2"),
        "--train", str(folder / "train.jsonl"), "--validation", str(folder / "validation.jsonl"),
        "--holdout", str(held), "--tokenizer", str(vocab), "--device", "cpu", "--mini-fixtures",
        "--steps", str(steps), "--max-anchors", "0", "--draft-lr", "0.001", "--freeze-base",
        "--save-every", str(steps)])
    with contextlib.redirect_stdout(io.StringIO()):
        metrics = stage2.train(args)
    policy = load_policy(folder / "stage2", "cpu")
    check(metrics["complete"] and policy.flash is not None, "Incomplete Stage 2 update")
    check(kora.weights_digest(model.export_weights()) == kora.weights_digest(policy.model.export_weights()),
          "Stage 2 modified the frozen target")
    return policy, metrics


@torch.inference_mode()
def reference(policy, ids):
    from policy_math import PointerRows
    x = torch.tensor([ids], dtype=torch.long, device="cpu")
    m = policy.model.eval()
    h, info = m.features(x, taps=True)
    cols = torch.arange(len(ids))
    logits = torch.nn.functional.linear(h[0], m.emb.weight)
    probs = PointerRows(m, x, h, info).logp(cols).exp()[0]
    draft = policy.flash(m.emb.weight, x, info, torch.zeros_like(cols), cols)
    return torch.stack((logits, probs, draft), dim=1).numpy()


@torch.inference_mode()
def greedy_reference(policy, ids, count):
    from rollout import KVCache
    cache = KVCache(policy, 1, len(ids)+count, speculative=False)
    p = cache.append(torch.tensor([ids]), last_only=True)[0, -1]
    result = []
    for _ in range(count):
        result.append(p.argmax().item())
        p = cache.append(torch.tensor([[result[-1]]]))[0, -1]
    return result


def compare(rust, image, prompt, *, seed=4829, temp=0., count=64, runs=9):
    options = ["--ids", rust.ids("mtp_prompt", prompt), "--tokens", count,
               "--runs", runs, "--temperature", temp, "--seed", seed, "--top-p", 0.9]
    plain = rust.cli("generate", image, *options)
    spec = rust.cli("generate", image, *options, "--spec")
    check(len(plain["tokens"]) == count and plain["tokens"] == spec["tokens"], "Speculative divergence")
    check(spec["target_calls"] <= plain["target_calls"] and spec["accepted"] <= spec["proposals"],
          "Invalid speculative counters")
    return dict(prompt=prompt, greedy=plain["tokens"], matches=count, temperature=temp, seed=seed, runs=runs,
                proposals=spec["proposals"], accepted=spec["accepted"], acceptance=spec["acceptance"],
                target_calls=spec["target_calls"], ordinary_calls=plain["target_calls"],
                plain_tps=plain["generation_tps"], spec_tps=spec["generation_tps"],
                speedup=spec["generation_tps"]/plain["generation_tps"],
                plain_seconds=plain["seconds"], spec_seconds=spec["seconds"])


def interop(a, rust, counted):
    from posttrain_common import load_policy
    folder = rust.tmp / "stage2-interop"
    policy, metrics = train_fixture(folder)
    snapshot = max((folder / "stage2" / "checkpoints").glob("update-*.pt"))
    base = folder / "base" / "export.pt"
    post = folder / "stage2" / "export.pt"
    output = dict(training_steps=metrics["step"], validation=metrics["validation"], frozen=True,
                  family=policy.flash.metadata()["family"], history=policy.flash.history, checks={})
    ids = [0, 9, 18, 19, 20, 21, 19, 20, 21, 0, 11, 12, 11]
    ids += [8+(i*19+i//3) % 97 for i in range(282)]
    ids += [0, 11, 12, 11]
    ref = reference(policy, ids)
    images = {}
    for name, path in (("production", base), ("stage2", post), ("snapshot", snapshot)):
        meta, weights = kora.load_checkpoint(path)
        image = folder / f"{name}.kora2"
        exported = kora.export(meta, weights, image, "FP32")
        images[name] = image
        mtp = name != "production"
        pre, _ = rust.parity(image, ids, mtp=mtp)
        decode, _ = rust.parity(image, ids, mode="decode", mtp=mtp)
        err = np.abs(pre-ref[:, :pre.shape[1]]).max(axis=(0, 2))
        check(float(err.max()) < 2e-5, f"Production logit error {name}: {err}")
        check(np.array_equal(pre, decode), "Production prefill and cache disagree")
        check(np.array_equal(pre[10:13], pre[-3:]), "KoraFlash leaked across BOS")
        output["checks"][name] = dict(rows=len(ids), k0_max_logit_diff=float(err[0]),
                                      probability_max_diff=float(err[1]), k1_max_logit_diff=float(err[2]) if mtp else None,
                                      prefill_decode_max_diff=0., cross_bos_max_diff=0., export=exported)
    restored = load_policy(snapshot, "cpu")
    check(kora.weights_digest(restored.flash.state_dict()) == kora.weights_digest(policy.flash.state_dict()),
          "Resume snapshot and export have different drafts")
    output["snapshot_matches_export"] = True
    payload = torch.load(post, weights_only=True, map_location="cpu")
    payload["koraflash"]["slot"][0, 0] += 1
    bad = folder / "bad-sidecar.pt"
    torch.save(payload, bad)
    try:
        kora.load_checkpoint(bad)
    except ValueError as exc:
        check("binding" in str(exc), "Wrong rejection for modified sidecar")
    else:
        raise AssertionError("Mismatched sidecar accepted")
    output["modified_sidecar"] = "rejected"
    scenarios = dict(mixed=[0, 71, 90, 64, 71, 90], repeated=[0, 73, 74, 75, 73, 74, 75],
                     ordinary=[0, 33, 45, 57, 60, 98, 61])
    output["rollouts"] = {}
    for label, prompt in scenarios.items():
        score = compare(rust, images["stage2"], prompt)
        teacher = greedy_reference(policy, prompt, 64)
        check(score["greedy"] == teacher, "Rust and PyTorch greedy output mismatch")
        score["pytorch_matches"] = 64
        output["rollouts"][label] = score
    output["sampled"] = compare(rust, images["stage2"], scenarios["mixed"], temp=.75, runs=3)
    output["wrapped_history"] = compare(rust, images["stage2"], ids[:235], count=64, runs=3)
    check(sum(v["accepted"] for v in output["rollouts"].values()) > 0 and
          sum(v["accepted"]-v["proposals"] for v in output["rollouts"].values()) < 0,
          "Both the acceptance and correction paths must be exercised")
    check(compare(counted, images["snapshot"], scenarios["mixed"], runs=2)["matches"] == 64,
          "Instrumented speculation mismatch")
    output["decode_allocations"] = 0
    output["http_spec"] = http_check(rust, images["stage2"], folder / "mini.json", spec=True)
    output["compression"] = {}
    meta, weights = kora.load_checkpoint(post)
    for mode in a.MODES:
        path = folder / f"flash-{mode}.kora2"
        exported = kora.export(meta, weights, path, mode)
        header, base, _ = a.read_image(path)
        state = dict(policy.model.state_dict())
        state.update({"flash."+k: v for k, v in policy.flash.state_dict().items()})
        with path.open("rb") as f, torch.no_grad():
            for name, info in header["tensors"].items():
                f.seek(base+info["offset"])
                state[name].copy_(a.decode_tensor(f.read(info["nbytes"]), info))
        expected = reference(policy, ids[:43])
        rows, _ = rust.parity(path, ids[:43], mtp=True)
        delta = np.abs(expected-rows).max(axis=(0, 2))
        check(float(delta.max()) < 2e-5, "Compressed sidecar mismatch")
        sample = compare(rust, path, scenarios["repeated"], runs=3)
        output["compression"][mode] = dict(export=exported, k0_max_logit_diff=float(delta[0]),
                                        k1_max_logit_diff=float(delta[2]), spec_matches=sample["matches"])
    # The repeated phrase occurs in the training fixture. This is a separate
    # high-acceptance stress test and must not be used as a quality estimate.
    trained, additional = train_fixture(folder / "overfit", steps=128)
    high = folder / "memorized.kora2"
    kora.export(*kora.load_checkpoint(folder / "overfit" / "stage2"), high, "FP32")
    profile = compare(rust, high, scenarios["repeated"])
    check(greedy_reference(trained, scenarios["repeated"], 64) == profile["greedy"],
          "Strong-draft greedy mismatch")
    output["memorized_stress"] = dict(steps=128, validation=additional["validation"], **profile)
    return output
