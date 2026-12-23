"""Independent policy and decoder oracles, plus a tiny real on-policy training job."""
from __future__ import annotations

import copy
import json
import math

import torch

from check_rlvr_driver import expect
from rlvr_config import Settings
from rlvr_data import Task, prompt_ids
from rlvr_rollout import BatchedCache, ImageWriter, NativeRollout, cached_step
from rlvr_train import (Sample, advantages, assert_frozen, learning_rate, log_probs,
                        make_optimizer, optimize, pack, policy_terms, resume_checkpoint,
                        routing_state, train)
from rlvr_verify import VerifierPool
import kora_data as kd
import kora_model as km
import kora_train as kt
import export_kora_bin as binary


def example(prompt, response, reward=0):
    return Sample(prompt, response, reward, "synthetic", "math", {})


def tiny_config():
    return km.Config(vocab=320, d=48, layers=4, heads=6, kv=2, ff=96, context=128,
                     bi=61, tri=47, mem=8, static_layers=(0, 2), shared_layers=(1, 3),
                     sem_heads=2, sem_side=8, sem_key=8, sem_value=8, chunk_tokens=64, depth_stride=2)


def tokenizer(home):
    corpus = ["def square(n): return n*n", "Give the final number or fraction in " + r"\boxed{...}.",
              "A synthetic token test with abc, code, integers and nested braces. What is 1+1?"] * 20
    tok = kd.fit(corpus, 320)
    path = home / "tokenizer.json"
    path.write_text(tok.to_str(), encoding="utf8")
    return tok, path


def synthetic_model(home, cfg, tp, seed=173):
    torch.manual_seed(seed)
    m = km.Model(cfg).eval()
    with torch.no_grad():
        for reader in m.semantic.values():
            for name in ("b1", "b2", "ema1", "ema2"):
                getattr(reader, name).uniform_(-0.2, 0.2)
    meta = dict(tokenizer_sha256=kt.sha_file(tp), stage="synthetic")
    path = home / "model_bf16.pt"
    kt.export(path, m, meta, torch.arange(cfg.vocab))
    return km.load_model(path)


@torch.no_grad()
def parity(model):
    prompt = [0, 3, 35, 40, 35, 40, 5, 4]
    samples = [example(prompt, [35, 40, 35, 72, 5]),
               example([0, 64, 19, 0, 3, 46, 5, 4], [46, 64, 1]),
               example([0, 3, 65, 5, 4], [24, 0, 35, 41])]
    x, y, isolated = pack(samples, "cpu")
    current, lam, _ = log_probs(model, x, y, isolated)
    assert torch.count_nonzero(current[y == -100]) == 0
    assert (y[0, :len(prompt)-1] == -100).all() and y[0, len(prompt)-1] == 35
    assert int((y >= 0).sum()) == 9 and (y[2, 5:] == -100).all()
    assert torch.count_nonzero(lam) > 0
    max_incremental = max_mixture = max_cache = 0.
    for i, row in enumerate(samples):
        cache = model.make_cache()
        for j in range(len(row.prompt) + len(row.response) - 1):
            token = x[i:i+1, j:j+1]
            h, info = model.features(token, cache=cache)
            if y[i, j] < 0:
                continue
            p = info["pointer"]
            lm = model.head(h).float()
            target = int(y[i, j])
            probability = km.full_probs(lm, p)[0, 0, target]
            expected = probability.log()
            pmass = sum(float(a) for a, src in zip(p["alpha"][0, 0], p["src"][0]) if int(src) == target)
            gate = float(p["lam"][0, 0])
            explicit = math.log((1 - gate) * float(lm.softmax(-1)[0, 0, target]) + gate * pmass)
            max_mixture = max(max_mixture, abs(explicit - float(current[i, j])))
            max_incremental = max(max_incremental, abs(float(current[i, j] - expected)))
    # Batched KV with ragged, left-BOS-padded prompts and independent document resets.
    cache = BatchedCache(model, len(samples), x.shape[1])
    for start, end in [(0, 4)] + [(j, j+1) for j in range(4, x.shape[1])]:
        distribution = cached_step(model, x[:, start:end], cache)
        scores, _ = model(x[:, :end])
        max_cache = max(max_cache, float((distribution.log() - scores[:, -1]).abs().max()))
    original, _ = model(x)
    altered = x.clone()
    altered[:, 9:] = 101
    future = float((original[:, :9] - model(altered)[0][:, :9]).abs().max())
    altered = x.clone()
    altered[1, 1:3] = torch.tensor([84, 99])
    prior = float((original[1, 3:] - model(altered)[0][1, 3:]).abs().max())
    # Labels and all masked tokens after the BOS are also irrelevant to prior labels.
    assert max(max_incremental, max_mixture, max_cache) < 1e-5, (max_incremental, max_mixture, max_cache)
    assert future == prior == 0., (future, prior)
    return dict(incremental_max_abs=max_incremental, explicit_mixture_max_abs=max_mixture,
                batched_kv_max_abs=max_cache, future_max_abs=future, prior_document_max_abs=prior,
                response_labels=9, prompt_labels=0)


def formulas():
    cfg = Settings()
    rewards = torch.tensor([[0., 1., 0., 0.], [1., 1., 1., 1.], [0., 0., 0., 0.], [0., 1., 0., 1.]])
    adv, active = advantages(rewards)
    assert active.tolist() == [True, False, False, True]
    assert adv.tolist() == [[-.25, .75, -.25, -.25], [0.] * 4, [0.] * 4, [-.5, .5, -.5, .5]]
    ratio = [[0.60, 0.85, 1.25, 1.5, 8.], [0.6, 0.99, 1.27, 1.5, 0.1]]
    old = torch.full((2, 5), -4., dtype=torch.float64, requires_grad=True)
    ref = torch.full((2, 5), -3.2, dtype=torch.float64, requires_grad=True)
    live = (old.detach() + torch.tensor(ratio, dtype=torch.float64).log()).requires_grad_()
    valid = torch.tensor([[True, True, True, True, False]] * 2)
    gain = torch.tensor([.75, -.25], dtype=torch.float64)
    loss, kl, clips = policy_terms(live, old, ref, gain, valid, cfg)
    max_diff = 0.
    for i, row in enumerate(ratio):
        for j, r in enumerate(row):
            a = float(gain[i])
            clipped = max(.8, min(1.28, r))
            d = .8 - math.log(r)
            expected_kl = math.exp(d) - 1. - d
            expected = -min(r * a, clipped * a) + .015 * expected_kl
            if j == 4:
                expected_kl = expected = 0.
            max_diff = max(max_diff, abs(expected - loss[i, j].item()), abs(expected_kl - kl[i, j].item()))
    assert max_diff < 1e-12 and int(clips.sum()) == 4
    loss.sum().backward()
    assert old.grad is None and ref.grad is None
    assert torch.isfinite(live.grad).all() and torch.count_nonzero(live.grad[:, -1]) == 0
    # Exact expectation of k3 under the policy equals the categorical forward KL.
    probs = torch.tensor([[.2, .5, .3]], dtype=torch.float64)
    other = torch.tensor([[.6, .3, .1]], dtype=torch.float64)
    _, k3, _ = policy_terms(probs.log(), probs.log(), other.log(), gain[:1], valid[:1, :3], cfg)
    kl_diff = abs(float((probs * k3).sum() - (probs * (probs / other).log()).sum()))
    assert kl_diff < 1e-14
    assert learning_rate(cfg, 1) < learning_rate(cfg, 10) == cfg.lr
    assert abs(learning_rate(cfg, cfg.steps) - .1 * cfg.lr) < 1e-15
    return dict(max_term_error=max_diff, exact_kl_expectation_error=kl_diff, active_groups=int(active.sum()),
                skipped_groups=2, asymmetric_clips=int(clips.sum()), old_and_ref_detached=True)


def full_size():
    torch.manual_seed(1973)
    model = km.Model().eval()
    n = sum(p.numel() for p in model.parameters())
    assert n == 189_108_388
    result = parity(model)
    before = routing_state(model)
    inputs = [example([0, 3, 128, 27, 128, 27, 5, 4], [128, 27, 5], 1),
              example([0, 3, 128, 27, 128, 27, 5, 4], [23, 24, 5])]
    x, y, isolated = pack(inputs, "cpu")
    lp, _, mtp = log_probs(model, x, y, isolated, draft=True)
    terms, _, _ = policy_terms(lp, lp.detach(), lp.detach() - .02, torch.tensor([.5, -.5]), y >= 0, Settings())
    loss = terms.sum() / 16 - .02 * mtp[0].sum() / 3
    loss.backward()
    norms = {}
    for name in ("emb.weight", "memory.tables.0.weight", "semantic.4.query.weight", "bank.values.weight",
                 "pointer.gate.weight", "pointer.confidence", "pointer.witness.credit",
                 "depth.1.query", "layers.0.q.weight", "mtp.fuse.weight"):
        grad = dict(model.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm().item() > 0., name
        norms[name] = grad.norm().item()
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
    assert norm > 0
    assert_frozen(model, before)
    return dict(params=n, **result, grad_norm=norm, gradient_norms=norms, ema_frozen=True)


@torch.no_grad()
def reference_dump(model, prefix):
    x = torch.tensor([prefix])
    h, info = model.features(x, cache=model.make_cache())
    lm = model.head(h)
    p = info["pointer"]
    logits = km.full_probs(lm, p).clamp_min(torch.finfo(torch.float32).tiny).log()
    draft = model.head(model.mtp(h, x, model))
    ids, _ = km.generate(model, prefix, 12, spec=False)
    return dict(prompt=prefix, lm_logits=lm[0].tolist(), logits=logits[0].tolist(),
                argmax=logits[0].argmax(-1).tolist(), ids=ids, mtp_logits=draft[0].tolist(),
                slots=[v for r in info["semantic"].values() for v in r["slots"].flatten().tolist()],
                rollback=True, guarded=False, **{"lambda": p["lam"].flatten().tolist()},
                lift=p["lift"].flatten().tolist())


def native_parity(home, model, tp, runner, cpu, sim, prefix):
    image = home / "verify.bin"
    ImageWriter(model, tp).write(image)
    ref = home / "ref.json"
    ref.write_text(json.dumps(reference_dump(model, prefix)), encoding="utf8")
    reports = {}
    for device, exe in (("cpu", cpu), ("cuda-sim", sim)):
        result = json.loads(runner([exe, "verify", "--model", image, "--ref", ref, "--device", device]).stdout)
        assert result["pass"]
        reports[device] = {k: v for k, v in result.items() if isinstance(v, (int, float, str, bool))}
    return reports


def prefitted_model(home, tok, tp, task):
    """Fit a two-outcome toy policy. The actual engine must sample and the verifier must grade."""
    m = synthetic_model(home, tiny_config(), tp)
    row = prompt_ids(tok, task, 110)
    samples = [example(row, kd.plain(tok, digit) + [kd.END]) for digit in ("2", "3")]
    opt = torch.optim.AdamW(m.parameters(), lr=0.005, weight_decay=0)
    x, y, isolated = pack(samples, "cpu")
    for step in range(60):
        opt.zero_grad(set_to_none=True)
        lp, _, _ = log_probs(m, x, y, isolated)
        if (lp[:, -1].exp() > 0.96).all() and (lp[:, -2].exp() > 0.35).all():
            break
        (-lp.sum() / 4).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
        opt.step()
    assert (lp[:, -1].exp() > .85).all(), lp[:, -2:].exp()
    kt.export(home / "model_bf16.pt", m, m.export_meta, m.frequency)
    return km.load_model(home / "model_bf16.pt"), step + 1


def accumulation(home):
    """Compare sharded PPO gradients to an independent, whole-batch NLL gradient."""
    _, tp = tokenizer(home)
    source = synthetic_model(home, tiny_config(), tp)
    reference = copy.deepcopy(source).requires_grad_(False)
    prompt = [0, 3, 18, 19, 18, 19, 5, 4]
    active = [example(prompt, ids, reward) for ids, reward in [
        ([18, 5], 1.), ([31, 31, 19, 41, 5], 0.), ([19, 18, 5], 1.), ([40, 35, 40, 35, 19, 5], 0.)]]
    skipped = [example(prompt, [34, 5], 0.) for _ in range(4)]
    x, y, isolated = pack(active, "cpu")
    results = {}
    for normalization, denominator in (("fixed", 32), ("tokens", 16)):
        whole = copy.deepcopy(source)
        # At the first on-policy step the PPO surrogate has gradient -A * grad(log p).
        # Kora's full training NLL provides an independent gradient oracle.
        nll = whole.nll(x, y, isolated=isolated)[0]
        expected = (nll.sum(1) * torch.tensor([.5, -.5, .5, -.5])).sum() / denominator
        expected.backward()
        errors = []
        for batch in (1, 3, 4):
            actual = copy.deepcopy(source)
            cfg = Settings(steps=1, epochs=1, micro_batch=batch, max_tokens=8, group_size=4,
                           grad_clip=1e5, beta=0., normalization=normalization)
            opt = torch.optim.SGD(actual.parameters(), lr=cfg.lr)
            stats = optimize(actual, reference, opt, skipped + active, cfg, 1)
            assert stats["normalizer"] == denominator and stats["active_groups"] == 1
            assert stats["response_tokens"] == 16
            for (name, p), (label, q) in zip(actual.named_parameters(), whole.named_parameters()):
                assert name == label and (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    errors.append(float((p.grad - q.grad).abs().max()))
        assert max(errors) < 1e-5, (normalization, max(errors))
        results[normalization] = dict(denominator=denominator, max_grad_error=max(errors), microbatches=[1, 3, 4])
    return results


def integration(home, runner, cpu, sim):
    tok, tp = tokenizer(home)
    task = Task("math/fixture", "math", "What is 1+1?", answer="2")
    m, prefit_steps = prefitted_model(home, tok, tp, task)
    cfg = Settings(steps=1, group_size=8, prompts=1, max_tokens=8, max_prompt=110, micro_batch=3,
                   batch=4, epochs=2, lr=2e-5, mtp_anchor=.02, sft_anchor=.01, code_fraction=0.,
                   resample_rounds=0, evaluate=False)
    ref = copy.deepcopy(m).requires_grad_(False)
    initial = {k: v.clone() for k, v in ref.state_dict().items()}
    prefix = prompt_ids(tok, task, cfg.max_prompt)
    identity = dict(sft_sha256=kt.sha_file(home / "model_bf16.pt"), synthetic=True)
    opt = make_optimizer(m, cfg)
    skipped = [example(prefix, [15, 5], r) for r in [0.] * 8 + [1.] * 8]
    assert optimize(m, ref, opt, skipped, cfg, 1)["skipped"] and not opt.state
    assert all(torch.equal(v, initial[k]) for k, v in m.state_dict().items())
    work, mirror = home / "work", home / "mirror"
    engine = NativeRollout(m, tp, cfg.batch, executable=cpu, device="cpu", scratch=home)
    try:
        with VerifierPool(2, synthetic=True) as pool:
            report = train(m, ref, tok, [task], engine, pool, cfg, work, mirror, tp, identity)
    finally:
        engine.close()
    stats = json.loads((work / "progress.json").read_text(encoding="utf8"))
    assert report["steps"] == report["cycles"] == 1 and not stats["skipped"]
    assert stats["normalizer"] == 64 and 0 < stats["pass_rate"] < 1 and stats["grad_norm"] > 0
    assert stats["mtp_nll"] > 0 and stats["active_groups"] == 1 and stats["optimizer_steps"] == 2
    assert not torch.equal(m.emb.weight, initial["emb.weight"])
    assert all(torch.equal(v, initial[k]) for k, v in ref.state_dict().items())
    assert_frozen(m, routing_state(ref))
    for name in ("model_bf16.pt", "config.json", "latest.pt", "tokenizer.json"):
        kt.verify_snapshot(mirror / name)
        assert (work / name).read_bytes() == (mirror / name).read_bytes()
    restored = km.load_model(mirror / "model_bf16.pt")
    meta = restored.export_meta
    assert meta["stage"] == "rlvr" and meta["step"] == 1 and meta["rlvr"] == identity
    for name, value in restored.state_dict().items():
        src = m.state_dict()[name]
        expected = src.bfloat16().float() if name in dict(m.named_parameters()) else src
        assert torch.equal(value, expected), name
    optimizer = make_optimizer(restored, cfg)
    expect(ValueError, lambda: resume_checkpoint(mirror / "latest.pt", restored, optimizer, cfg, {}))
    step, cycle, tokens = resume_checkpoint(mirror / "latest.pt", restored, optimizer, cfg, identity)
    assert (step, cycle, tokens) == (1, 1, stats["response_tokens"]) and optimizer.state
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in m.state_dict().items())
    final = km.load_model(mirror / "model_bf16.pt")
    binary.export(mirror / "model_bf16.pt", tp, home / "standard.bin")
    ImageWriter(final, tp).write(home / "fast.bin")
    assert (home / "standard.bin").read_bytes() == (home / "fast.bin").read_bytes()
    checks = native_parity(home, final, tp, runner, cpu, sim, [0, 13, 33, 13, 0, 47, 21, 21, 5, 4])
    return dict(prefit_steps=prefit_steps, **report, pass_rate=stats["pass_rate"], grad_norm=stats["grad_norm"],
                kl_div=stats["kl_div"], mtp_nll=stats["mtp_nll"], exact_resume=True,
                frozen_reference=True, fast_export_byte_identical=True, native=checks)
