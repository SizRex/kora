"""Offline release audit. No transport, GPU, subprocesses or external artifacts."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError("run without -O so all audit assertions execute")
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", MPLBACKEND="Agg",
                  TMPDIR=str(ROOT), TEMP=str(ROOT), TMP=str(ROOT))
BLOCKED = []


def barrier(event, args):
    if ((event.startswith("socket.") and event != "socket.gethostname")
            or event.startswith(("subprocess.", "os.exec", "os.spawn", "os.startfile",
                                 "os.system", "os.posix_spawn", "os.fork", "os.popen"))):
        BLOCKED.append(event)
        raise PermissionError("offline CPU audit blocked "+event)


sys.addaudithook(barrier)
import argparse
import ast
from contextlib import redirect_stdout
import csv
import gc
import hashlib
import io
import itertools
import json
import math
import random
import socket
import tempfile
import zipfile
from unittest.mock import patch

SCRATCH = tempfile.TemporaryDirectory(prefix=".cpu-", dir=ROOT, ignore_cleanup_errors=True)
TMP = Path(SCRATCH.name)
os.environ.update(MPLCONFIGDIR=str(TMP/"mpl"), TORCHINDUCTOR_CACHE_DIR=str(TMP/"inductor"),
                  HF_HOME=str(TMP/"hf"), XDG_CACHE_HOME=str(TMP/"xdg"),
                  TMPDIR=str(TMP), TEMP=str(TMP), TMP=str(TMP))
tempfile.tempdir = str(TMP)
# The CPU venv takes precedence. Optional Windows wheels can be shared read-only.
if os.name == "nt":
    sys.path.append(str(Path(sys.base_prefix)/"Lib/site-packages"))

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision("highest")

import pilot_v6_kora_v2 as pilot
import run_v6_kora_v2 as driver
import v6_bayes_guard as bayes
import v6_data as data
import v6_delta as delta
import v6_eval as evaluation
import v6_state_bench as sb
from v6_contract import LOCAL, PAYLOAD, PLOTS, REPORTS, digest, source_sha
from v6_core import BOS, C, V, MISSING, GreedyState, full_probs, masks
from v6_costs import measure_cost, compare_costs, write_csv
from v6_models import Model, Config, NAMES, twist
from v6_optim import optimizer
from v6_semantic import Semantic, SharedSemBank, MODES, marginal_top

CPU = torch.device("cpu")
TINY = Config(d=64, heads=4, kv=2, ff=224, bi=256, tri=128, sem_side=8)
SEED = 4829
ZIP_NAME = "ByteJEPA-Kora-v2-Arena-CPU.zip"


def rejects(exception, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exception:
        return
    raise AssertionError(f"{fn} should have rejected the input")


def error(a, b):
    assert a.shape == b.shape
    return float((a.detach()-b.detach()).abs().max())


def finite(x):
    return bool(torch.isfinite(x).all())


def hash_state(m, exclude=()):
    h = hashlib.sha256()
    for name, value in m.state_dict().items():
        if name in exclude:
            continue
        h.update(name.encode())
        h.update(memoryview(value.detach().cpu().contiguous().view(-1).numpy()))
    return h.hexdigest()


def offline():
    assert not torch.cuda.is_initialized() and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    rejects(PermissionError, socket.socket)
    rejects(PermissionError, socket.getaddrinfo, "offline.invalid", 443)
    rejects(PermissionError, sys.audit, "subprocess.Popen", "offline-self-test")
    rejects(RuntimeError, data.cloud, ROOT)
    rejects(RuntimeError, next, data.parquet("en", ROOT))
    rejects(RuntimeError, data.obtain_data, ROOT, 512, None)
    rejects(RuntimeError, pilot.main, ["--run-id", "test"])
    rejects(ValueError, data.reuse_path, "/content/../cache")
    assert not torch.cuda.is_initialized()
    return dict(cpu_only=True, synthetic_only=True, socket_denied=True, dns_denied=True,
                processes_denied=True, cloud_only=True, cu=0)


def wy_checks():
    torch.manual_seed(127)
    stats = []
    for signed in (False, True):
        for t in (1, 2, 63, 64, 65, 139, 1024):
            b, h, d = 2, 4, 32
            shape = (b, t, h, d)
            q, k = [F.normalize(torch.randn(shape), dim=-1) for _ in range(2)]
            v = torch.randn(shape)
            z = torch.randn(shape[:-1]).tanh()
            z[:, ::17, 0], z[:, ::19, 1], z[:, ::13, 2] = -1., 1., 0.
            a = (torch.randn(shape[:-1])+4).sigmoid()
            a[:, ::23, 0], a[:, ::7, 2] = 0., 1.
            eta, gate = [torch.rand(shape[:-1]) for _ in range(2)]
            bos = torch.zeros(b, t, dtype=torch.bool)
            for i in (0, 5, 6, 32, 63, 64, 70, 127, 192, 521, 939):
                if i < t:
                    bos[0, i] = True
            if t > 73:
                bos[1, 73::119] = True
            state = (torch.randn(b, h, d, d) * .17).requires_grad_()
            parts = [a.requires_grad_() for a in (q, k, v, z, a, eta, gate)]
            serial = delta.delta_serial(*parts, bos, state, signed)
            wy = delta.delta_wy(*parts, bos, state, signed)
            vectors = [torch.randn_like(y) for y in serial]
            grads = [torch.autograd.grad(out, (*parts, state), vectors) for out in (serial, wy)]
            grad = {key: error(x, y) for key, x, y in zip(
                ("q", "k", "v", "z", "alpha", "eta", "g", "S_in"), *grads)}
            with torch.no_grad():
                start, carry, outs = 0, state, []
                for end in sorted(set(min(t, n) for n in (1, 42, 64, 77, 135, 512, t))):
                    cur, carry = delta.delta_wy(*(p[:, start:end] for p in parts),
                                               bos[:, start:end], carry, signed)
                    outs.append(cur)
                    start = end
            row = dict(signed=signed, tokens=t, output=error(wy[0], serial[0]),
                       state=error(wy[1], serial[1]), gradients=grad,
                       segmented=max(error(torch.cat(outs, 1), serial[0]), error(carry, serial[1])))
            assert max(row["output"], row["state"], row["segmented"], *grad.values()) < 1e-4, row
            stats.append(row)
    q = F.normalize(torch.randn(40, 32, dtype=torch.float64), dim=-1)
    proj = q[:, :, None] * q[:, None, :]
    eye = torch.eye(32, dtype=torch.float64)
    j = eye - 2*proj
    z = torch.linspace(-1., 1., 40, dtype=torch.float64)
    transition = eye - (1-z[:, None, None])*proj
    upper = float(torch.linalg.matrix_norm(transition, ord=2).max())
    involution = error(j @ j, eye.expand_as(j))
    assert upper < 1.+1e-12 and involution < 1e-12
    x = torch.randn(5, 512)
    assert torch.equal(twist(twist(x)), x)
    return dict(chunk_size=delta.CHUNK, cases=stats, norm_upper=upper, J2_error=involution,
                max_forward=max(max(r["state"], r["output"], r["segmented"]) for r in stats),
                max_backward=max(max(r["gradients"].values()) for r in stats))


def compile_checks():
    from torch._dynamo.testing import CompileCounterWithBackend
    torch.manual_seed(291)
    graphs = {}
    for signed, batch, t in ((False, 1, 129), (True, 2, 1024)):
        module = delta.SignedDeltaMemory(512, signed=signed)
        counter = CompileCounterWithBackend("aot_eager")
        compiled = torch.compile(module, fullgraph=True, dynamic=False, backend=counter)
        x = torch.randn(batch, t, 512, requires_grad=True)
        s = torch.randn(batch, 4, 32, 32, requires_grad=True)
        errors = []
        for offset in (3, 5):
            bos = torch.zeros(batch, t, dtype=torch.bool)
            bos[:, offset::73] = True
            ref, fast = module(x, bos, s), compiled(x, bos, s)
            vectors = [torch.randn_like(y)*.1 for y in ref[:2]]
            grad = [torch.autograd.grad(out[:2], (x, s, *module.parameters()), vectors)
                    for out in (ref, fast)]
            errors.append(max(*(error(a, b) for a, b in zip(*grad)),
                              error(ref[0], fast[0]), error(ref[1], fast[1])))
        assert max(errors) < 1e-4 and counter.frame_count == 1, (errors, counter.frame_count)
        graphs["signed" if signed else "positive"] = dict(backend="aot_eager", shape=list(x.shape),
            fullgraph=True, graphs=counter.frame_count, ops=counter.op_count, max_error=max(errors))
        torch.compiler.reset()
    m = Model("V5", TINY).train()
    x, y = sample(2, 75)
    counter = CompileCounterWithBackend("eager")
    run = torch.compile(m, fullgraph=True, backend=counter, dynamic=False)
    torch.manual_seed(5512)
    raw, _ = m(x, y)
    raw.backward()
    baseline = {k: p.grad.clone() for k, p in m.named_parameters()}
    m.zero_grad(set_to_none=True)
    torch.manual_seed(5512)
    loss, _ = run(x, y)
    loss.backward()
    worst = max(error(p.grad, baseline[k]) for k, p in m.named_parameters())
    assert error(loss, raw) < 1e-5 and worst < 1e-4 and counter.frame_count == 1
    graphs["folded_training"] = dict(backend="eager", graph_count=counter.frame_count,
                                      max_gradient_error=worst, ops=counter.op_count, fullgraph=True)
    torch.compiler.reset()
    # Exercise the actual training callable, including a nonempty recurrent carry,
    # a prebuilt document mask, CE recomputation, optimizer steps and EMA commits.
    schedule = data.PackedSchedule(dict(x=[np.arange(180, dtype=np.uint16) % 17,
                                           np.arange(141, dtype=np.uint16) % 13]), 2, 64)
    torch.manual_seed(203)
    m = Model("V5", TINY)
    compiler = torch.compile
    counter = CompileCounterWithBackend("aot_eager")
    def cpu_backend(fn, **kw):
        return compiler(fn, backend=counter, **kw)
    with patch.object(torch, "compile", cpu_backend):
        history = pilot.train(m, schedule, CPU, True)
    assert history["tokens"] == 321 and history["steps"] == 3 and counter.frame_count == 1
    graphs["packed_train_step"] = dict(backend="aot_eager", graphs=counter.frame_count,
                                       updates=history["steps"], tokens=history["tokens"], fullgraph=True)
    torch.compiler.reset()
    return graphs


def flex_checks():
    """Trace the same block-mask factory on CPU without loading a CUDA backend."""
    from torch._dynamo.testing import CompileCounterWithBackend
    import v6_core as core
    torch.manual_seed(505)
    compiler = torch.compile
    def cpu_compile(fn, **kw):
        return compiler(fn, backend="eager", **kw)
    with patch.object(torch, "compile", cpu_compile):
        pack = core.flex_builder()
    x, y = sample(2, 137)
    x[1, 21], y[1, 20] = BOS, -100
    prepared = masks(x, None, None, pack)
    sparse = prepared[1]
    q, k, v = [torch.randn(2, heads, 137, 16, requires_grad=True) for heads in (4, 2, 2)]
    actual = sparse.attend(q, k, v)
    reference = core.tile_attention(q, k, v, False, core.document_mask(sparse.docs)[:, None])
    grads = [torch.autograd.grad(out.sum(), (q, k, v)) for out in (reference, actual)]
    diff = error(reference, actual)
    grad_diff = max(error(a, b) for a, b in zip(*grads))
    assert max(diff, grad_diff) < 1e-4
    m = Model("V5", TINY).train()
    state = torch.randn(2, 4, 32, 32)
    counter = CompileCounterWithBackend("eager")
    run = compiler(m, backend=counter, fullgraph=True, dynamic=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, info = run(x, y, state=state, prepared=prepared)
    loss.backward()
    assert info["state"].dtype == torch.float32 and finite(info["state"])
    assert all(r["probs"].dtype == torch.float32 for r in info["semantic"].values())
    assert finite(loss)
    m.zero_grad(set_to_none=True)
    x, y = sample(2, 137)
    x[0, 81], y[0, 80] = BOS, -100
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _ = run(x, y, state=info["state"].detach(), prepared=masks(x, None, None, pack))
    loss.backward()
    assert counter.frame_count == 1 and finite(loss), counter.frame_count
    assert all(p.grad is not None and finite(p.grad) for p in m.parameters())
    torch.compiler.reset()
    return dict(cpu_backend="eager", mask_length=137, flex_vs_sdpa=diff, gradient_error=grad_diff,
                folded_bf16_graphs=counter.frame_count, fp32_state=True, fp32_key_cosines=True)


def sample(b, t):
    x = torch.randint(10, 126, (b, t))
    loop = torch.tensor([12, 22, 33, 12, 22, 33, 12, 24, 33, 12, 22, 33, 33, 33])
    x[:, 1:15] = loop
    for pos in (0, 31, 65, 66, 98, 134):
        if pos < t:
            x[:, pos] = BOS
    y = x.roll(-1, 1)
    y[:, -1] = 15
    y[y == BOS] = -100
    return x, y



def isolation(m):
    """Differentiate with respect to input activations, never the tied output matrix."""
    m.eval()
    torch.manual_seed(9176)
    x, _ = sample(1, 142)
    x[:, 66] = 15
    boundary, cut = 65, 110
    history = x.clone()
    history[:, :boundary] = torch.randint(201, 358, (1, boundary))
    history[:, [0, 7, 42, 59]] = BOS
    future = x.clone()
    future[:, cut:] = torch.randint(415, 651, (1, x.size(1)-cut))
    future[:, cut+1] = BOS
    future[:, cut+10] = BOS

    def outputs(ids):
        h, info = m.features(ids)
        raw = m.head(h)
        scores = full_probs(raw, info["pointer"]).clamp_min(1e-38).log()
        draft = m.mtp(h, ids, m)
        return (raw, scores, draft, info["pointer"]["lam"], info["pointer"]["alpha"]), info["state"]

    embeddings = []
    hook = m.emb.register_forward_hook(lambda _, args, out: embeddings.append(out))
    try:
        base, state = outputs(x)
    finally:
        hook.remove()
    assert len(embeddings) == 2
    with torch.no_grad():
        prefix_changed, changed_state = outputs(history)
        suffix_changed, _ = outputs(future)
        def diff(other, span):
            return max(error(o[:, span], b[:, span]) for o, b in zip(other, base))
        prev_diff = diff(prefix_changed, slice(boundary, None))
        future_diff = diff(suffix_changed, slice(None, cut))
        if state is not None:
            prev_diff = max(prev_diff, error(changed_state, state))
        # Non-vacuous perturbations within the visible document.
        assert error(base[1][:, cut+4:], suffix_changed[1][:, cut+4:]) > 0
        assert error(base[1][:, 2:boundary], prefix_changed[1][:, 2:boundary]) > 0
    def derivatives(span, hidden):
        objective = sum((tensor[:, span] * torch.randn_like(tensor[:, span])).sum() for tensor in base)
        grad = torch.autograd.grad(objective, embeddings, retain_graph=True)
        assert all(finite(g) and float(g[:, span].abs().sum()) > 0 for g in grad)
        return max(float(g[:, hidden].abs().max()) for g in grad)
    future_grad = derivatives(slice(0, cut), slice(cut, None))
    cross_grad = derivatives(slice(boundary, None), slice(None, boundary))
    results = dict(logit_diff=future_diff, future_grad=future_grad, cross_doc_diff=prev_diff,
                   cross_doc_grad=cross_grad)
    assert all(value == 0. for value in results.values()), (m.name, results)
    return results


@torch.inference_mode()
def streaming(m):
    torch.manual_seed(199)
    m.eval()
    x, y = sample(1, 140)
    h, ref = m.features(x)
    target = full_probs(m.head(h), ref["pointer"]).clamp_min(1e-38).log()
    assert float((target.exp().sum(-1)-1.).abs().max()) < 2e-6
    nll, base, nll_info = m.nll(x, y)
    valid = y >= 0
    gathered = -target.gather(-1, y.clamp_min(0)[..., None]).squeeze(-1)
    assert error(nll[valid], gathered[valid]) < 1e-5 and (nll[~valid] == 0).all()
    assert error(-m.head(h).log_softmax(-1).gather(-1, y.clamp_min(0)[..., None]).squeeze(-1)[valid],
                 base[valid]) < 1e-5
    assert error(nll_info["pointer"]["lam"], ref["pointer"]["lam"]) < 1e-6
    cache, draft = m.make_cache(), m.make_cache(True)
    parts, drafts = [], []
    previous = torch.zeros_like(h[:, :1])
    start = 0
    calls = [0]*len(m.layers)
    seen = []
    def count(index):
        def collect(_, args, out):
            # Canonical tie replays are uncached, padded to the full context.
            if args[0].size(1) != C:
                calls[index] += 1
        return collect
    def shared(_, args):
        pair = args[2]
        if args[0].size(1) != C:
            seen.append(tuple(x.data_ptr() for x in pair))
    hooks = [layer.kv.register_forward_hook(count(i)) for i, layer in enumerate(m.layers)]
    hooks += [r.register_forward_pre_hook(shared) for r in m.reverse]
    try:
        for length in (61, 4, 1, 1, 1, 17, 47, 6, 1, 1):
            ids = x[:, start:start+length]
            out, info = m.features(ids, cache=cache)
            parts.append(full_probs(m.head(out), info["pointer"]).clamp_min(1e-38).log())
            draft_logits = draft.advance(torch.cat((previous, out[:, :-1]), 1), ids, True)
            drafts.append(draft_logits)
            previous = out[:, -1:]
            start += length
    finally:
        for hook in hooks:
            hook.remove()
    assert start == cache.pos == draft.pos == x.size(1)
    assert calls == [len(parts)]*len(m.layers), calls
    assert cache.kv.shape == (6 if m.folded else 12, 2, 1, 4, 1024, 64)
    if m.folded:
        expected = [tuple(z.data_ptr() for z in cache.kv[i].unbind()) for i in reversed(range(6))]
        assert seen == expected*len(parts)
        assert len({r.q.weight.data_ptr() for r in m.reverse}) == 6
        assert not any(hasattr(r, "kv") for r in m.reverse)
    results = dict(prefill_decode=error(target, torch.cat(parts, 1)),
                   mtp_decode=error(m.head(m.mtp(h, x, m)), torch.cat(drafts, 1)))
    if m.delta:
        results["state"] = error(ref["state"], cache.state)
        with patch.object(delta, "delta_wy", delta.delta_serial):
            direct, direct_info = m(x)
        results["serial_log_prob"] = error(target, direct)
        results["serial_state"] = error(ref["state"], direct_info["state"])
        carry = cache.state.clone()
        cache.reset(keep_state=True)
        assert (not cache.kv.count_nonzero() and not cache.copy_kv.count_nonzero()
                and (cache.ids == MISSING).all() and cache.last_key is None
                and cache.last_alignment is None and cache.pos == 0)
        cont = torch.randint(1, 200, (1, 69))
        explicit, explicit_info = m(cont, state=carry)
        first = m(cont[:, :64], cache=cache)[0]
        rest = torch.cat([m(t, cache=cache)[0] for t in cont[:, 64:].split(1, 1)], 1)
        results["carry_after_clear"] = error(explicit, torch.cat((first, rest), 1))
        results["carry_state"] = error(explicit_info["state"], cache.state)
        assert error(explicit, m(cont)[0]) > 1e-7
        cache.reset()
        assert cache.state is None
    # Compare both verification branches to independent one-token decoding,
    # including a rejected BOS that must roll back every auxiliary cursor.
    prompt = x[:, :29]
    for accept in (False, True):
        normal = GreedyState(m, prompt, draft=True)
        spec = GreedyState(m, prompt, draft=True)
        first = normal.single()
        proposed = normal.next if accept else torch.full_like(first, BOS)
        expected = torch.cat((first, normal.single()), 1) if accept else first
        committed = spec.speculate(override=proposed)
        assert torch.equal(expected, committed) and spec.accepted == int(accept)
        assert torch.equal(normal.next, spec.next)
        a, b = normal.cache, spec.cache
        assert (a.pos == b.pos == normal.draft.pos == spec.draft.pos and torch.equal(a.ids, b.ids)
                and torch.equal(a.start, b.start) and not b.transaction and b.first_state is None)
        assert not b.kv[..., b.pos:, :].count_nonzero() and not b.copy_kv[:, :, b.pos:].count_nonzero()
        pairs = [(normal.last, spec.last), (a.kv, b.kv), (a.copy_kv, b.copy_kv),
                 (a.last_key, b.last_key), (a.last_alignment, b.last_alignment),
                 (normal.draft.kv, spec.draft.kv)]
        if m.delta:
            pairs.append((a.state, b.state))
        results["mtp_accept" if accept else "mtp_rollback"] = max(error(u, v) for u, v in pairs)
        assert torch.equal(normal.single(), spec.single()) and torch.equal(normal.next, spec.next)
    greedy, drafted = GreedyState(m, prompt), GreedyState(m, prompt, draft=True)
    for _ in range(3):
        live = drafted.speculate()
        assert torch.equal(live, torch.cat([greedy.single() for _ in range(live.size(1))], 1))
        assert torch.equal(greedy.next, drafted.next)
    results["live_draft_kv"] = error(greedy.cache.kv, drafted.cache.kv)
    assert max(results.values()) < 1e-4, (m.name, results)
    return dict(errors=results, physical_kv=len(calls), reverse_storage_checks=len(seen))


def update(m):
    torch.manual_seed(345)
    opt = optimizer(m, CPU)
    mu = {id(p) for g in opt.muon.param_groups for p in g["params"]}
    adam = {id(p) for g in opt.adamw.param_groups for p in g["params"]}
    assert mu and adam and not mu & adam and mu | adam == {id(p) for p in m.parameters()}
    if m.bank.u is not None:
        assert id(m.bank.u) in adam
    if m.delta:
        assert id(m.delta.control.weight) in adam and id(m.delta.out.weight) in mu
        assert id(m.delta.qkv.weight) in mu
    m.train()
    x, y = sample(2, 82)
    losses = []
    watched = {k: p for k, p in m.named_parameters() if k.startswith(
        ("delta.", "bank.u", "reverse.")) or k in ("layers.0.q.weight", "pointer.confidence", "mtp.fuse.weight")}
    old = {name: p.detach().clone() for name, p in watched.items()}
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        if step:
            x, y = sample(2, 79)
        loss, info = m(x, y)
        assert finite(loss) and finite(info["loss_parts"])
        loss.backward()
        assert all(p.grad is not None for p in m.parameters())
        grad = {name: float(p.grad.norm()) for name, p in watched.items()}
        for name, p in m.named_parameters():
            if name == "delta.control.weight":
                for i, label in enumerate(("z", "alpha", "eta", "g")):
                    heads = p.grad.view(4, 4, -1)[i].norm(dim=-1)
                    assert (heads > 0).all()
                    grad[label+"_min_head"] = float(heads.min())
            if name == "bank.u":
                assert (p.grad.flatten(1).norm(dim=-1) > 0).all()
        assert all(math.isfinite(g) and g > 0 for g in grad.values()), (m.name, grad)
        if not step:
            first = grad
        norm_total = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        assert 0 < float(norm_total) < math.inf
        opt.step()
        m.after_optimizer_step(info, y >= 0)
        losses.append(float(loss.detach()))
        del info, loss
    assert all(finite(p) for p in m.parameters())
    assert all(not torch.equal(p, old[k]) for k, p in watched.items()), m.name
    assert all(reader.b1.count_nonzero() and reader.ema2.count_nonzero() for reader in m.semantic.values())
    opt.zero_grad(set_to_none=True)
    return dict(losses=losses, muon_tensors=len(mu), adamw_tensors=len(adam), grad_norms=first,
                changed_after_two_steps=len(watched))


def full_models():
    checks, costs, initialization = {}, [], {}
    for name in NAMES:
        print("  testing", name, flush=True)
        torch.manual_seed(SEED)
        m = Model(name)
        initialization[name] = hash_state(m, exclude=("bank.u",))
        costs.append(measure_cost(m))
        checks[name] = dict(isolation=isolation(m), streaming=streaming(m), training=update(m))
        del m
        gc.collect()
    assert initialization[NAMES[0]] == initialization[NAMES[1]]
    assert initialization[NAMES[2]] == initialization[NAMES[3]] == initialization[NAMES[4]]
    compare_costs(costs)
    p = [r["params"] for r in costs]
    assert p[0] == p[2] == p[3] == 60_306_576 and p[1] == p[4] == p[0]+4096
    assert costs[2]["flops_token"] == costs[3]["flops_token"]
    assert costs[5]["kv_bf16_bytes"]*2 == costs[4]["kv_bf16_bytes"] == 12*2**20
    assert 40 <= costs[5]["layer_saving_vs_V4_pct"] <= 45 and p[5] < p[4]
    assert [r["state_fp32_bytes"] for r in costs] == [0, 0] + [16384]*4
    return dict(models=checks, paired_initialization_sha256=initialization, costs=costs)



@torch.no_grad()
def semantic_checks():
    from dataclasses import replace
    torch.manual_seed(388)
    rejects(ValueError, Config, sem_side=63)
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        c = replace(TINY, sem_side=n)
        r, bank = Semantic(c, "xor"), SharedSemBank(c, "xor")
        z = torch.randn(1, 5, c.d)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, ids, p = r.route(z, bank)
        assert ids.max() < n*n and ids.min() >= 0 and p.dtype == torch.float32
        assert torch.allclose(p.sum(-1), torch.ones_like(p[..., 0]))
        axis = torch.arange(n)
        xor = axis[:, None] ^ axis[None, :]
        assert torch.equal(xor.sort(-1).values, axis.expand(n, n))
        assert torch.equal(xor.T.sort(-1).values, axis.expand(n, n))
    c = Config()
    h, n, k = c.sem_heads, c.sem_side, 4
    reader, bank = Semantic(c, "xor"), SharedSemBank(c, "xor")
    x = torch.randn(1, 512, c.d)
    a, b, d = reader.scores(reader.pre(x), bank)
    # Strictly prefer matching pairs, then flip the interaction by reversing the query.
    contrast = []
    for sign in (1., -1.):
        aa, bb, dd = reader.scores(reader.pre(sign*x), bank)
        pure = aa[..., :2, None] + bb[..., None, :2]
        i, j = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1])
        idx = (i ^ j).expand(h, x.size(1), -1)
        raw = pure + c.sem_lambda * dd.gather(-1, idx).view_as(pure)
        def interaction(score):
            return score[..., 0, 0]+score[..., 1, 1]-score[..., 0, 1]-score[..., 1, 0]
        assert float(interaction(pure).abs().max()) < 2e-6
        contrast.append(interaction(raw))
    best = torch.argmax(contrast[0])
    positive, negative = [float(t.flatten()[best]) for t in contrast]
    assert positive > .1 and abs(positive+negative) < 1e-5
    axis = torch.arange(n)
    xor = axis[:, None] ^ axis[None, :]
    term = d[:, :8, xor]
    assert max(float(term.sum(-1).abs().max()), float(term.sum(-2).abs().max())) < 1e-5
    reader.b1.normal_(0, .1)
    reader.b2.normal_(0, .1)
    left, right = a+reader.b1[:, None], b+reader.b2[:, None]
    full = (left[..., :, None] + right[..., None, :]).flatten(-2)
    orig, keys = full.topk(2*k+1)
    vals, i, j = marginal_top(left, right, 2*k)
    assert torch.equal(vals, orig[..., :2*k]) and torch.equal(i*n+j, keys[..., :2*k])
    ids, weights = reader.select(a, b, d)
    shortlist_scores = vals + reader.bonus(d, i, j)
    exact_shortlist = (i*n+j).gather(-1, shortlist_scores.topk(k).indices)
    assert torch.equal(ids, exact_shortlist)
    global_ids = (full + c.sem_lambda*d[:, :, xor.flatten()]).topk(k).indices
    matches = (ids[..., :, None] == global_ids[..., None, :]).any(-1)
    certified = orig[..., k-1] - orig[..., 2*k] > 2*abs(c.sem_lambda)
    assert certified.any() and matches[certified].all()
    recall = float(matches.float().mean())
    assert recall > .95
    unbalanced = a.gather(-1, ids//n)+b.gather(-1, ids%n)+reader.bonus(d, ids//n, ids%n)
    assert torch.allclose(weights, unbalanced.softmax(-1))
    # A constructed adversarial list demonstrates that the bound is sufficient only.
    synthetic_left = torch.full((h, 1, n), -10.)
    synthetic_left[..., 0] = 0.
    synthetic_right = -torch.arange(n).float().expand(h, 1, n)*.01
    synthetic_d = torch.zeros_like(synthetic_right)
    synthetic_d[..., 8] = 1.
    synthetic_d = synthetic_d-synthetic_d.mean(-1, keepdim=True)
    reader.b1.zero_()
    reader.b2.zero_()
    excluded, _ = reader.select(synthetic_left, synthetic_right, synthetic_d)
    assert not (excluded == 8).any() and int((synthetic_right+c.sem_lambda*synthetic_d)[0, 0].argmax()) == 8
    for mode in MODES:
        r, s = Semantic(c, mode), SharedSemBank(c, mode)
        _, slots, probs = r.route(x[:, :16], s)
        assert slots.size(-1) == (8 if mode == "top2k" else 4)
        assert finite(probs) and (s.u is not None) == (mode in ("xor", "bilinear"))
        if s.u is not None:
            assert s.u.numel() == 4096
    from v6_core import commit_readers
    readers = {str(i): Semantic(c, "xor") for i in c.readers}
    hits = {key: torch.zeros(h, n*n, dtype=torch.int64) for key in readers}
    valid = torch.ones(2, 1024, dtype=torch.bool)
    for _ in range(48):
        ids = {}
        for key, r in readers.items():
            _, slots, _ = r.route(torch.randn(2, 1024, c.d), bank)
            table = slots.permute(2, 0, 1, 3).reshape(h, -1)
            hits[key].scatter_add_(1, table, torch.ones_like(table))
            ids[key] = slots
        commit_readers(readers, ids, valid, True)
    union = torch.stack(list(hits.values())).sum(0)
    dead = {key: int((val == 0).sum()) for key, val in {**hits, "union": union}.items()}
    assert all(value == 0 for value in dead.values()) and all(r.ema1.count_nonzero() and r.b2.count_nonzero() for r in readers.values())
    assert all(finite(r.b1) and r.b1.abs().max() <= 6. for r in readers.values())
    return dict(positive_contrast=positive, reversed_contrast=negative,
                marginal_2k_exact=True, reranked_shortlist_exact=True, dense_recall=recall,
                certified_rows=int(certified.sum()), comparisons=matches.numel(), global_topk_not_guaranteed=True,
                load_test_tokens=48*valid.numel(), dead_slots=dead, union_dead_pct=0.,
                min_union_hits=int(union.min()), modes=list(MODES))



def guard_checks():
    torch.manual_seed(90)
    dtype = torch.float64
    decisions = torch.tensor(list(itertools.product((0, 1), repeat=4)), dtype=torch.bool)
    totals, worst, online_error = [], 0., 0.
    guard32 = bayes.BayesianCopyGuard()
    assert sum(p.numel() for p in guard32.parameters()) == 0 and guard32.d.nbytes == 16
    for t in (1, 7, 53, 256, 511):
        for kind in ("mixed", "helpful", "stale"):
            g = torch.rand(t, dtype=dtype) ** 2 * .9
            g[::11] = 0.
            p0 = torch.rand(t, dtype=dtype)*.18 + .005
            mass = {"mixed": torch.rand(t, dtype=dtype)**4,
                    "helpful": torch.full_like(g, .98), "stale": torch.zeros_like(g)}[kind]
            p1 = p0*(1.-g)+mass*g
            u, v = p0.log(), p1.log()
            trace = bayes.trace(u, v, g, multiplier=.7)
            cls = bayes.classes(g)
            # Direct marginalization of 16 full sequence likelihoods in log space.
            strategies = torch.where(decisions[:, cls], v[None], u[None])
            prefixes = strategies.cumsum(-1)
            direct = torch.logaddexp(v.cumsum(0), prefixes.logsumexp(0)-math.log(16.))-math.log(2.)
            measured = trace["B3"].cumsum(0)
            discrepancy = error(direct, measured)/math.log(2.)
            worst = max(worst, discrepancy)
            prior = F.pad(prefixes[:, :-1], (1, 0))
            base_prior = F.pad(v[:-1].cumsum(0), (1, 0))
            weight = torch.cat((prior-math.log(16.), base_prior[None]), 0).softmax(0)
            direct_gate = g*(weight[-1] + (weight[:-1]*decisions[:, cls]).sum(0))
            assert error(direct_gate, trace["adjusted"]) < 1e-11
            assert ((trace["adjusted"] >= 0.) & (trace["adjusted"] <= g)).all()
            assert error(trace["B1"].exp(), p0*.3+p1*.7) < 1e-12
            two = torch.logaddexp(u.cumsum(0), v.cumsum(0))-math.log(2.)
            assert error(trace["B2"].cumsum(0), two)/math.log(2.) < 1e-11
            guard = bayes.BayesianCopyGuard(dtype=dtype)
            guard32.reset()
            gates, online, rounded = [], [], []
            for j in range(t):
                gx = guard.predict(g[j])
                gates.append(gx)
                online.append(torch.log((1.-gx)*p0[j]+gx*mass[j]))
                rounded.append(guard32.predict(g[j].float()))
                guard.observe(g[j], u[j], v[j])
                guard32.observe(g[j], u[j], v[j])
            online_error = max(online_error, error(torch.stack(online).cumsum(0), direct)/math.log(2.))
            assert error(torch.stack(gates), direct_gate) < 1e-11
            assert error(torch.stack(rounded), direct_gate.float()) < 2e-6
            guard.reset()
            assert not guard.d.count_nonzero()
            qbits = -measured/math.log(2.)
            korabits = -v.cumsum(0)/math.log(2.)
            best = -prefixes.max(0).values/math.log(2.)
            vs_kora, vs_best = float((qbits-korabits).max()), float((qbits-best).max())
            assert vs_kora <= 1.+1e-11 and vs_best <= 5.+1e-11
            report = bayes.document(torch.stack((u, v, g, torch.ones_like(g)), -1), .7)
            assert abs(report["G_oracle"]-float(korabits[-1]-best[-1])) < 1e-11
            totals.append(dict(kind=kind, tokens=t, vs_kora=vs_kora, vs_min16=vs_best))
    assert max(online_error, worst) < 1e-11
    bos = torch.zeros_like(g, dtype=torch.bool)
    bos[[0, 20, 33, 75, 76, 222]] = True
    packed = bayes.trace(u, v, g, bos=bos)
    changed = v.clone()
    changed[:76] += 1.
    suffix = bayes.trace(u, changed, g, bos=bos)
    assert torch.equal(packed["adjusted"][76:], suffix["adjusted"][76:])
    changed = v.clone()
    changed[263:] -= 7.
    alter = bayes.trace(u, changed, g, bos=bos)
    assert torch.equal(packed["adjusted"][:264], alter["adjusted"][:264])
    assert (packed["prior"][bos] == 0).all()
    # Optimum of (1+2f)(1-.8f) is f=.375, distinct from either endpoint.
    calibration = torch.tensor([[.2, .6], [.5, .1]], dtype=dtype).log()
    assert abs(bayes.fit_static([calibration])-.375) < 1e-11
    return dict(max_factorization_bits=worst, max_streaming_bits=online_error,
                state_bytes=guard32.d.nbytes, parameters=0, causal=True, reset=True,
                strategies=len(decisions), documents=totals, max_vs_kora_bits=max(r["vs_kora"] for r in totals),
                max_vs_min16_bits=max(r["vs_min16"] for r in totals))



def fixtures():
    return dict(
        arc=[dict(question="Which number follows 2?", choices=dict(text=["3", "7", "8"], label=["A", "B", "C"]), answerKey="A")],
        hella=[dict(activity_label="A walk", ctx_a="A child", ctx_b="opens a gate", endings=["and walks.", "and freezes.", "and waits.", "and waves."], label="0")],
        piqa=[dict(goal="Hold a warm cup", sol1="Use the handle.", sol2="Drop it.", label=0)],
        lambada=[dict(text="The rain stopped and the sky was blue")],
        human=[dict(prompt="def f(x):\n", canonical_solution="    return x + 1\n", test="assert f(0)==1")],
        mbpp=[dict(text="Return a sum.", code="def add(a,b):\n    return a+b\n", test_list=["assert add(1,2)==3"])])


def cache_checks():
    """Train a real ByteLevel BPE on generated strings and round-trip a 1 MiB fixture."""
    import string
    rng = random.Random(731)
    words = ["".join(rng.choices(string.ascii_lowercase, k=8)) for _ in range(13_000)]
    source = " ".join(words)+"\n"
    raw, val, filters = {}, {}, {}
    for i, (domain, goal) in enumerate(data.byte_goals(1).items()):
        text = (source[i*83:]+source[:i*83]) * (goal//len(source)+1)
        raw[domain] = [text[j:min(goal, j+4096)] for j in range(0, goal, 4096)]
        val[domain] = [f"Entry {i} part {j}. "+("Rare 7891 fox. "*(j+2)) for j in range(5)]
        filters[domain] = dict(train_docs=len(raw[domain]), train_bytes=goal,
                               val_docs=len(val[domain]), val_bytes=sum(len(s.encode()) for s in val[domain]))
    val["wiki"] = ["Topic 1. Topic 1. abc.", "Note 2. Note 2. Note 2.", "Table 23. Table 23."]
    tok = data.fit(raw)
    table = data.byte_table(tok)
    train = {k: data.encode_docs(tok, v, table) for k, v in raw.items()}
    encoded = {k: data.encode_docs(tok, v, table) for k, v in val.items()}
    bench = {k: v*data.BENCH_COUNTS[k] for k, v in fixtures().items()}
    doc_hashes = {split: {key: data.sha("".join(values).encode()) for key, values in streams.items()}
                  for split, streams in (("train", raw), ("val", val))}
    meta = data.cache_meta(dict(mix=data.MIX, group_overlap=0, benchmarks=data.BENCH_COUNTS,
                                document_hashes=doc_hashes, filters=filters), 1, tok, train)
    root = TMP/"fixture"
    root.mkdir(exist_ok=True)
    sha = data.write_generation(root, (tok, train, encoded, bench, meta))
    assert data.generation_paths(root, 1) == (root, sha)
    fresh_tok, new_train, fresh_val, fresh_bench, fresh_meta = data.read_generation(root, sha, 1, meta)
    assert fresh_meta == meta and fresh_bench == bench and tok.to_str() == fresh_tok.to_str()
    for expected, actual in ((train, new_train), (encoded, fresh_val)):
        for key in expected:
            assert len(actual[key]) == len(expected[key])
            assert all(np.array_equal(a, b) for a, b in zip(expected[key], actual[key]))
    rejects(ValueError, data.check_generation, root, sha, 512)
    rejects(ValueError, data.check_generation, root, sha, 1, dict(meta, counts_sha="0"*64))
    payload = root/"train_en.u16"
    raw_ids = payload.read_bytes()
    payload.write_bytes(bytes([raw_ids[0] ^ 1])+raw_ids[1:])
    rejects(ValueError, data.read_generation, root, sha, 1, meta)
    payload.write_bytes(raw_ids)
    for mib in (256, 512):
        goals = data.byte_goals(mib)
        assert sum(goals.values()) == mib*2**20
        assert all(abs(n-mib*2**20*data.MIX[k]/100) < 1. for k, n in goals.items())
    # Token coverage and exact lane order across BOS and carry boundaries.
    streams = dict(sample=[np.arange(start, start+length, dtype=np.uint16)
                           for start, length in ((1, 150), (181, 33), (221, 78), (400, 193), (700, 11))])
    sched = data.PackedSchedule(streams, 2, 64)
    assert sched.sha256 == data.PackedSchedule(streams, 2, 64).sha256
    assert sched.sha256 != data.PackedSchedule(streams, 2, 64, seed=55).sha256
    observed = []
    for lane in range(2):
        ins, labels = sched.x[:, lane].flatten(), sched.y[:, lane].flatten()
        valid = labels < V
        cuts = np.flatnonzero((ins == BOS) & valid)
        for start, end in zip(cuts, [*cuts[1:], int(valid.sum())]):
            assert np.array_equal(ins[start+1:end], labels[start:end-1])
            observed.append(tuple(labels[start:end]))
    assert sorted(observed) == sorted(map(tuple, streams["sample"]))
    assert data.code_ok("def add(x):\n    return x+1\n") and not data.code_ok("# auto-generated\n")
    return (dict(synthetic_mib=1, bpe=tok.get_vocab_size(), files=len(data.CACHE_FILES),
                 train_tokens=meta["train_tokens"], integrity_rejections=3,
                 exact_256_512_mib=True, covered_targets=int(sched.valid.sum()), preserved_lanes=True),
            tok, train, fresh_val, list(map(len, table)))



@torch.no_grad()
def pointer_witness(tok):
    """Positive control with explicit register writes and Householder exchanges.

    No learned decoder or gold tokens enter the state. Decode p0 from S and
    look it up in the new table after an identical C-token delay.
    """
    pairs = [sb.pointer_pair(tok, random.Random(i+901), C, 15) for i in range(8)]
    rows = [row for pair in pairs for row in pair]
    b = len(rows)
    tail = sb.stack_rows(rows, "tail", CPU)
    partner = torch.arange(b) ^ 1
    assert torch.equal(tail, tail[partner]) and not (tail == BOS).any() and tail.size(1) == 1024
    assert all(x.prefix != y.prefix and x.table == y.table and x.label != y.label for x, y in pairs)
    basis = torch.eye(32)
    k = torch.zeros(b, 20, 4, 32)
    v = torch.zeros_like(k)
    for i, row in enumerate(rows):
        v[i, :5] = k[i, :5] = basis[:5, None]
        for j, (left, right) in enumerate(row.swaps):
            k[i, 5+j] = (basis[left]-basis[right])/math.sqrt(2.)
    z = torch.full((b, 20, 4), -1.)
    z[:, :5] = 0.
    ones = torch.ones_like(z)
    reset = torch.zeros(b, 20, dtype=torch.bool)
    reset[:, 0] = True
    s0 = torch.randn(b, 4, 32, 32)
    _, state = delta.delta_wy(k, k, v, z, ones, ones, ones, reset, s0, True)
    _, no_sign = delta.delta_wy(k, k, v, z, ones, ones, ones, reset, s0, False)
    assert torch.equal(no_sign, no_sign[partner])
    codes = torch.tensor([[sb.digit(tok, value) for value in row.table] for row in rows])
    labels = torch.tensor([row.label for row in rows])
    q = basis[0].expand(b, C, 4, 32)
    hold = torch.ones(b, C, 4)
    def answer(s):
        out, end = delta.delta_wy(q, q, torch.zeros_like(q), hold, hold, hold, hold, tail == BOS, s)
        assert error(s, end) < 1e-6
        pointer = out[:, -1, 0].argmax(-1)
        return codes.gather(1, pointer[:, None]).squeeze(1)
    original, swapped = answer(state), answer(state[partner])
    assert torch.equal(original, labels) and torch.equal(swapped, labels[partner])
    assert (original != swapped).all()
    return dict(pairs=len(pairs), context=C, original_correct=b, donor_correct=b, answer_flips=b,
                mechanism="deterministic register and codebook control", no_sign_loses_order=True)



@torch.no_grad()
def decoder_swap(tok):
    """Fit the real final V5 LoRA on ONE pair. A causal wiring test, not generalization."""
    torch.manual_seed(404)
    m = Model("V5").eval()
    rows = sb.pointer_pair(tok, random.Random(935), C, 12)
    tail = sb.stack_rows(rows, "tail", CPU)
    gold = torch.tensor([r.label for r in rows])
    assert torch.equal(tail[0], tail[1]) and gold[0] != gold[1]
    state = sb.encode_prefix(m, rows, CPU)
    assert error(state[0], state[1]) > 1e-6
    # Fit the 16-dimensional adapter to tied embedding prototypes. No update
    # to the encoder, recurrent memory, tokenizer, copy head or target table.
    observed = {}
    def capture(name):
        def hook(_, args):
            observed[name] = args[0][:, -1].double()
        return hook
    adapter = m.reverse[-1].lora_b
    hooks = [adapter.register_forward_pre_hook(capture("features")),
             m.final.register_forward_pre_hook(capture("residual"))]
    try:
        sb.last_distribution(m, tail, state)
    finally:
        for hook in hooks:
            hook.remove()
    x = observed["features"]
    target = F.normalize(m.emb.weight[gold].double(), dim=-1)*math.sqrt(m.c.d)
    assert torch.linalg.matrix_rank(x) == 2
    adjustment = torch.linalg.pinv(x) @ (target-observed["residual"])
    adapter.weight.add_(adjustment.mT.float())
    original = sb.last_distribution(m, tail, state)
    donor = sb.last_distribution(m, tail, state.flip(0))
    reset = sb.last_distribution(m, tail, None)
    a, b = original.argmax(-1), donor.argmax(-1)
    assert torch.equal(a, gold) and torch.equal(b, gold.flip(0)), (a, b, gold)
    assert torch.equal(reset.argmax(-1)[:1], reset.argmax(-1)[1:])
    assert error(donor, original.flip(0)) < 1e-4
    return dict(model=m.name, context=C, pairs_fitted=1, calibrated="last rank-16 LoRA only",
                argmax_vocabulary=V, state_difference=error(state[0], state[1]),
                answers=a.tolist(), swapped=b.tolist(), reset=reset.argmax(-1).tolist(),
                donor_max_error=error(donor, original.flip(0)), generalization_measured=False)



def synthetic_arena(tok, train_ids, val, lengths, costs):
    """Run all live scoring paths on synthetic token streams, preserving the real vocabulary."""
    from PIL import Image
    rare, _ = data.rare_set(train_ids)
    tasks = evaluation.build_tasks(tok, fixtures())
    overwrite = evaluation.overwrite_docs(tok, n=3)
    # Force evaluation across the actual C boundary, including the tail target.
    val["en"].append(np.tile(val["en"][0], 1024//len(val["en"][0])+2))
    sched = data.PackedSchedule(dict(mock=[np.arange(160, dtype=np.uint16) % 17,
                                           np.arange(93, dtype=np.uint16) % 23,
                                           np.arange(54, dtype=np.uint16) % 11]), 2, 64)
    results, details = {}, {}
    for row in costs:
        name = row["model"]
        print("  synthetic metrics", name, flush=True)
        torch.manual_seed(512)
        m = Model(name, TINY)
        hist = pilot.train(m, sched, CPU, False)
        assert hist["tokens"] == sched.tokens and hist["peak_vram_bytes"] == 0
        assert hist["steps"] == len(sched.valid) and hist["tok_s"] > 0
        frozen = hash_state(m)
        metrics = evaluation.natural(m, val, rare, lengths, CPU, 2, overwrite=overwrite)
        scores = {key: evaluation.benchmark(m, key, items, CPU, bs=2) for key, items in tasks.items()}
        assert hash_state(m) == frozen
        for key in ("arc", "hella", "piqa"):
            assert 0. <= scores[key]["acc"] <= 1. and 0. <= scores[key]["acc_norm"] <= 1.
        assert 0 <= scores["lambada"]["exact"] <= 1
        assert min(scores[k]["bpb"] for k in ("human", "mbpp")) > 0
        assert metrics["weighted_bpb"] > 0 and metrics["rare_bpb"] > 0
        for domain, docs in val.items():
            nbytes = sum(int(np.asarray(lengths)[doc].sum()) for doc in docs)
            assert metrics["domains"][domain]["bytes"] == nbytes
            assert metrics["domains"][domain]["tokens"] == sum(map(len, docs))
        for domain, d in metrics["bayes"]["domains"].items():
            assert set(d["bpb"]) == {"B0", "B1", "B2", "B3"}
            assert d["max_vs_Kora_bits"] <= 1.+1e-8 and d["max_vs_min16_bits"] <= 5.+1e-8
        torch.manual_seed(177)
        state = sb.probe(m, tok, CPU, seed=281, steps=6, examples=2, batch=2)
        assert hash_state(m) != frozen
        for phase in ("before", "after"):
            assert tuple(state[phase]) == sb.TASKS
            ptr = state[phase]["pointer"]
            assert ptr["max_donor_error"] < 1e-5 and ptr["max_reset_difference"] < 1e-5
            assert ptr["donor_agreement"] == 1.
            if m.delta is None:
                assert ptr["flip_rate"] == 0. and ptr["accuracy"] <= .5
            else:
                assert ptr["mean_swap_tv"] > 0.
        post = evaluation.natural(m, val, rare, lengths, CPU, 2, guard=False)
        metrics.update(cost=row, train=hist, benchmarks=scores, state_probe=state, after_probe=post)
        results[name] = metrics
        details[name] = dict(steps=hist["steps"], tokens=hist["tokens"], benchmarks=scores,
                             synthetic_mix=metrics["weighted_bpb"], rare=metrics["rare_bpb"],
                             post_probe_mix=post["weighted_bpb"], probe_steps=state["train_steps"],
                             state_after=state["after"], calibration=metrics["bayes"]["B1_multiplier"],
                             guard_domains=list(metrics["bayes"]["domains"]))
        del m
        gc.collect()
    ci = evaluation.bootstrap(results)
    expected = len(costs)*(len(costs)-1)//2
    assert ci["draws"] == 5000 and len(ci["comparisons"]) == expected
    for comp in ci["comparisons"].values():
        assert comp["weighted"]["bpb"]["valid_draws"] == 5000
        assert len(comp["weighted"]["bpb"]["ci95"]) == 2
    if len(results) >= 2:
        changed = list(results.values())[1]["domains"]["en"]["by_document"][0]
        changed[1] += 1
        rejects(ValueError, evaluation.bootstrap, results, 3)
        changed[1] -= 1
    images = TMP/"synthetic"
    pilot.plot(images, results, ci, synthetic=True)
    for name in PLOTS:
        with Image.open(images/name) as img:
            assert img.format == "PNG" and img.size == (1984, 1056)
            assert np.asarray(img.convert("RGB")).std() > 15.
        with Image.open(images/name) as img:
            img.verify()
    return dict(models=details, draws=ci["draws"], comparisons=expected,
                synthetic_plots=list(PLOTS), cost_model="full width", eval_width=TINY.d), results, ci



def driver_checks(results, ci, costs):
    """Pure in-process fake transport. The CLI entry point is never constructed."""
    import shutil
    assert driver.OPERATIONS == frozenset(("status", "upload", "exec", "download"))
    assert driver.HEARTBEAT_SECONDS == 300 and driver.MAX_RETRIES == 4
    args = driver.options(["--models", *[n[:2] for n in results], "--probe-steps", "6",
                           "--probe-examples", "2", "--progress-sec", "90", "--batch", "2"])
    args_alt = driver.options(["--models", "V1", "V5", "--sem-mode", "bilinear", "--mib", "256",
                               "--no-compile", "--no-state-probe", "--reuse-data-from", "/content/shared_cache_v6"])
    parsed = pilot.options(driver.pilot_argv(args_alt, "abc"))
    assert (not parsed.compile and not parsed.state_probe and parsed.mib == 256
            and parsed.models == [NAMES[1], NAMES[-1]] and parsed.sem_mode == "bilinear")
    assert args.keep_forever and args.compile and args.state_probe and not args.execute
    rejects(ValueError, driver.select_models, ["V1", "V1"])
    rejects(ValueError, driver.select_models, ["V9"])
    rejects(argparse.ArgumentTypeError, driver.checked_tag, "../invalid")
    for mode in MODES:
        assert driver.options(["--sem-mode", mode]).sem_mode == mode
    with patch.object(driver, "command", side_effect=AssertionError("dry run constructed transport")):
        driver.main(["--models", "V2"])
    ast.parse(driver.SUPERVISOR)
    sha, tag = source_sha(ROOT), "offline"
    remote = "/content/v6_"+tag
    names = list(results)
    server = TMP/"mock_server"
    server.mkdir(exist_ok=True)
    reporter = pilot.Reports(server, tag, sha, names)
    data.save(server/"manifest.json", dict(run_id=tag, source_sha=sha, models=names,
                                         train_tokens=next(iter(results.values()))["train"]["tokens"],
                                         state_probe=True))
    data.save(server/"results.json", results)
    data.save(server/"bootstrap.json", ci)
    write_csv(server/"costs.csv", costs)
    for name in PLOTS:
        shutil.copyfile(TMP/"synthetic"/name, server/name)
    reporter.emit("training", step=1)
    running = (server/"state.json").read_bytes()
    reporter.emit("finished", status="complete")
    complete = (server/"state.json").read_bytes()
    rejects(ValueError, driver.validate_zip, server/"compact.zip", True, "stale", sha, names)
    rejects(ValueError, driver.validate_zip, server/"compact.zip", True, tag, "bad_sha", names)
    rejects(ValueError, driver.validate_zip, server/"progress.zip", True, tag, sha, names)

    class Wire:
        def __init__(self, mode):
            self.mode, self.now, self.claimed = mode, 0., False
            self.calls, self.launches, self.beats, self.probes = [], [], [], []
            self.progress = self.finals = 0
            self.started = self.uploaded = 0.

        def pause(self, seconds):
            assert seconds >= 0
            self.now += seconds

        def state(self):
            return complete if self.now-self.started >= 645 else running

        def __call__(self, op, *parts, timeout):
            assert op in driver.OPERATIONS and timeout > 0
            self.calls.append(op)
            if op == "status":
                return "Status: BUSY | Hardware: L4" if self.mode == "busy" else "Status: READY | Hardware: L4"
            if op == "upload":
                assert parts[1] == remote+".zip"
                with zipfile.ZipFile(parts[0]) as z:
                    assert tuple(z.namelist()) == PAYLOAD and not z.testzip()
                    for name in PAYLOAD:
                        assert z.read(name) == (ROOT/name).read_bytes()
                self.uploaded = self.now
                return ""
            if op == "exec":
                script = Path(parts[1])
                code = script.read_text(encoding="utf-8")
                parsed = ast.parse(code)
                assert parts[0] == "-f"
                if script.name != "launch.py":
                    assert remote in code
                if script.name == "exists.py":
                    self.probes.append(self.now)
                    if self.mode == "unknown":
                        raise ConnectionError("read unavailable")
                    return "V6_DIRECTORY_"+tag+(" PRESENT" if self.claimed else " ABSENT")
                if script.name == "kernel_heartbeat.py":
                    assert "read_text" in code and "Popen" not in code and "write_text" not in code
                    self.beats.append(self.now-self.started)
                    if self.mode == "beat_glitch" and len(self.beats) == 1:
                        raise ConnectionError("mock heartbeat")
                    return "V6_HEARTBEAT_"+tag+" "+self.state().decode()
                assert script.name == "launch.py" and not self.claimed
                opts = ast.literal_eval(parsed.body[-1].value.args[0])
                assert opts["source_sha"] == sha and opts["models"] == names and opts["tag"] == tag
                assert pilot.options(opts["argv"]).models == names and "mkdir(exist_ok=False)" in code
                self.launches.append(self.now)
                if (self.mode in ("absent", "unknown") or
                    (self.mode == "retry" and len(self.launches) == 1)):
                    raise ConnectionError("simulated WebSocket disconnect before claim")
                self.claimed = True
                self.started = self.now
                if self.mode == "lost_ack":
                    raise ConnectionError("simulated disconnect after atomic mkdir")
                return "V6_LAUNCHED_"+tag
            assert op == "download"
            src, path = parts[0], Path(parts[1])
            if src == remote+"/state.json":
                payload = self.state()
            elif src == remote+"/progress.zip":
                self.progress += 1
                payload = (server/"progress.zip").read_bytes()
                if self.progress == 2:
                    payload = payload[:19]
                if self.progress == 3:
                    assert (path.parent/"progress.zip").read_bytes() == payload
            else:
                assert src == remote+"/compact.zip"
                self.finals += 1
                payload = (server/"compact.zip").read_bytes()
                if self.finals == 1:
                    payload = payload[:-15]
            path.write_bytes(payload)
            return ""

    histories = {}
    all_ops = []
    for mode in ("retry", "lost_ack", "resume", "beat_glitch"):
        wire, work = Wire(mode), TMP/("client_"+mode)
        opts = driver.options(["--resume", tag, "--progress-sec", "90"]) if mode == "resume" else args
        path = driver.drive(opts, wire, work, clock=lambda: wire.now, sleep=wire.pause, tag=tag)
        assert path.read_bytes() == (server/"compact.zip").read_bytes()
        assert not list(work.glob("*.part.*"))
        events = [json.loads(line)["event"] for line in (work/"events.jsonl").read_text().splitlines()]
        assert (events.count("progress_download_error") == 1 and events.count("compact_download_error") == 1
                and events[-1] == "complete")
        if mode == "resume":
            assert not wire.launches and not wire.probes and "status" not in wire.calls and "upload" not in wire.calls
            assert "attached" in events
        else:
            assert wire.launches[0]-wire.uploaded == 3.
            assert len(wire.launches) == (2 if mode == "retry" else 1)
        if mode == "lost_ack":
            assert "claimed_directory" in events and len(wire.probes) == 1
        assert wire.beats == ([300., 330., 600.] if mode == "beat_glitch" else [300., 600.]), wire.beats
        histories[mode] = dict(launch_seconds=wire.launches, probes=wire.probes,
                               heartbeat_seconds=wire.beats, final_attempts=wire.finals,
                               interrupted_progress_recovered=True)
        all_ops.extend(wire.calls)
    for mode in ("absent", "unknown", "busy"):
        wire, work = Wire(mode), TMP/("client_"+mode)
        work.mkdir()
        def start():
            driver.launch(args, wire, work, tag, remote, wire.pause, lambda *args, **kw: None)
        if mode == "unknown":
            start()
            assert len(wire.launches) == 1
        else:
            rejects(RuntimeError, start)
            assert len(wire.launches) == (5 if mode == "absent" else 0)
        histories[mode] = dict(launches=len(wire.launches), directory_probes=len(wire.probes))
        all_ops.extend(wire.calls)
    assert set(all_ops) == driver.OPERATIONS and not {"stop", "new"}.intersection(all_ops)
    return dict(operations=sorted(set(all_ops)), stop_calls=all_ops.count("stop"), new_calls=all_ops.count("new"),
                keep_forever=True, scenarios=histories, real_cli_calls=0)



def package(manifest):
    """Fixed order, permissions and timestamps. No cache directories or local config."""
    path = ROOT/ZIP_NAME
    tmp = TMP/ZIP_NAME
    files = sorted((*manifest, "audit.json"))
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in files:
            meta = zipfile.ZipInfo(name, (2026, 12, 23, 0, 0, 0))
            meta.create_system = 3
            meta.external_attr = 0o100644 << 16
            z.writestr(meta, (ROOT/name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(tmp) as z:
        assert z.namelist() == files and z.testzip() is None
        for name in files:
            assert z.read(name) == (ROOT/name).read_bytes()
    tmp.replace(path)
    checksums = "".join(f"{digest(ROOT/name)}  {name}\n" for name in ("audit.json", ZIP_NAME))
    (ROOT/"SHA256SUMS.txt").write_text(checksums, encoding="ascii", newline="\n")
    print("Release", path.name, digest(path), flush=True)


def audit(build=False):
    import importlib.metadata
    import shutil
    src = (*PAYLOAD, *(name for name in LOCAL if name != "costs.csv"))
    fingerprints = {name: digest(ROOT/name) for name in src}
    checks = {}
    def check(label, fn, *args):
        print(f"[{len(checks)+1:02}] {label}", flush=True)
        detail = fn(*args)
        checks[label] = dict(status="PASS", results=detail)
        print("  PASS", flush=True)
        gc.collect()
        return detail
    check("offline", offline)
    check("wy_scan", wy_checks)
    check("torch_compile", compile_checks)
    check("flex_attention_cpu", flex_checks)
    check("semantic_bank", semantic_checks)
    check("bayesian_guard", guard_checks)
    full = check("full_size_models", full_models)
    costs = full["costs"]
    write_csv(TMP/"costs.csv", costs)
    print(f"[{len(checks)+1:02}] cache_and_packing", flush=True)
    metadata, tok, train_ids, val, lengths = cache_checks()
    checks["cache_and_packing"] = dict(status="PASS", results=metadata)
    print("  PASS", flush=True)
    check("pointer_register_control", pointer_witness, tok)
    check("full_size_folded_decoder_swap", decoder_swap, tok)
    print(f"[{len(checks)+1:02}] synthetic_arena", flush=True)
    metrics, results, ci = synthetic_arena(tok, train_ids, val, lengths, costs)
    checks["synthetic_arena"] = dict(status="PASS", results=metrics)
    print("  PASS", flush=True)
    def simulate():
        with redirect_stdout(io.StringIO()):
            return driver_checks(results, ci, costs)
    check("transport_simulation", simulate)
    assert not torch.cuda.is_initialized()
    assert BLOCKED == ["socket.__new__", "socket.getaddrinfo", "subprocess.Popen"], BLOCKED
    assert all(fingerprints[name] == digest(ROOT/name) for name in src), "source changed during audit"
    (ROOT/"synthetic").mkdir(exist_ok=True)
    for name in PLOTS:
        shutil.copyfile(TMP/"synthetic"/name, ROOT/"synthetic"/name)
    (TMP/"costs.csv").replace(ROOT/"costs.csv")
    sources = {k: digest(ROOT/k) for k in sorted((*PAYLOAD, *LOCAL, *("synthetic/"+p for p in PLOTS)))}
    result = dict(status="PASS", passed=len(checks), total=len(checks), passed_percent=100,
                  scope="offline synthetic CPU, no CUDA kernels or live service requests",
                  source_sha=source_sha(ROOT), sources=sources,
                  external_hashes="SHA256SUMS.txt covers audit.json and the optional release ZIP",
                  environment=dict(python=sys.version.split()[0], torch=str(torch.__version__),
                      threads=torch.get_num_threads(), **{p: importlib.metadata.version(p) for p in
                                                          ("numpy", "matplotlib", "tokenizers", "pillow")}),
                  safety=dict(CU=0, network_calls=0, live_cli_calls=0, blocked_self_tests=BLOCKED),
                  checks=checks)
    tmp = TMP/"audit.json"
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)+"\n",
                   encoding="utf-8", newline="\n")
    tmp.replace(ROOT/"audit.json")
    driver.check_audit()
    if build:
        package(sources)
    print(f"PASS {len(checks)}/{len(checks)} | offline CPU | 0 CU", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--package", action="store_true", help="also create a deterministic ZIP after all checks")
    args = parser.parse_args()
    try:
        audit(args.package)
    finally:
        SCRATCH.cleanup()

