"""Adversarial document boundaries, draft alignment and numerical invariants."""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import replace

import torch
import torch.nn.functional as F

import pilot_v7_kora_v21 as pilot
from v7_cache import GreedyState
from v7_core import BOS, V, MISSING, masks, full_probs, flex_builder
from v7_frontier import CanonConv, HyperConnection
from v7_models import Model, draft_targets
from v7_optim import optimizer, ADAM_PEAK

DEVICE = torch.device("cpu")
SEED = 4829
TOL = 1e-5
V1_SHA = "830e127ad60d4a6c644fed4cb30f305318ebb67a2a218d231c9b93e7375fad96"


def error(a, b):
    if a.shape != b.shape:
        raise AssertionError((a.shape, b.shape))
    d = float((a.detach()-b.detach()).abs().max())
    if not math.isfinite(d):
        raise FloatingPointError("nonfinite error")
    return d


def sample(batch, t, seed=190):
    """Repeated random motifs, short documents, consecutive BOS and long runs."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    template = torch.randint(V, (batch, 97), generator=g)
    x = template[:, torch.arange(t) % 97].clone()
    corrupt = torch.rand(batch, t, generator=g) < .17
    x = torch.where(corrupt, torch.randint(V, x.shape, generator=g), x)
    cuts = [i for i in (0, 3, 7, 8, 39, 62, 63, 91, 128, 257, 511, 512, 717, 976) if i < t]
    x[:, cuts] = BOS
    if batch > 1:
        x[1, 15::56] = BOS
    next_ids = F.pad(x[:, 1:], (0, 1), value=BOS)
    y = torch.where(next_ids == BOS, torch.randint(V, x.shape, generator=g), next_ids)
    return x, y


def seeded_model(name):
    torch.manual_seed(SEED)
    return Model(name)


def fingerprint(m):
    h = hashlib.sha256()
    for key, tensor in sorted(m.state_dict().items()):
        h.update(key.encode())
        h.update(tensor.detach().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def baseline(m):
    """Golden values from the original V1 constructor and packed forward at seed 4829."""
    sha = fingerprint(m)
    assert sha == V1_SHA, sha
    x = (torch.arange(192).reshape(2, 96)*437 + 753) % V
    x[:, [0, 11, 45, 91]] = BOS
    y = (x*5+1787) % V
    logp = m.eval()(x)[0][1, [1, 7, 92], [42, 742, 954]]
    diff = error(logp, torch.tensor([-9.89093017578125, -10.088431358337402, -9.597111701965332]))
    torch.manual_seed(10)
    loss = float(m.train()(x, y)[0])
    assert diff <= TOL and abs(loss - 13.722858428955078) <= TOL
    assert m.c.readers == (3, 6, 9) and m.c.static_layers == (1, 10)
    assert tuple(m.bank.u.shape) == (4, 64, 16)
    return dict(state_sha256=sha, log_probability_error=diff, train_loss=loss)


def canon_reference():
    """Exhaust all 256 possible internal BOS layouts for a nine-token row."""
    torch.manual_seed(287)
    n, t, d = 256, 9, 17
    layer = CanonConv(d)
    x = torch.randn(n, t, d, requires_grad=True)
    bits = torch.arange(n)[:, None].bitwise_right_shift(torch.arange(t-1)) & 1
    cuts = F.pad(bits.bool(), (1, 0), value=True)
    ids = torch.where(cuts, BOS, 13)
    rel, _ = masks(ids, None, False)
    assert torch.equal(layer(x, rel), x)
    with torch.no_grad():
        layer.weight[1:].normal_(std=.25)
    actual = layer(x, rel)
    # Independent reference per document using grouped PyTorch conv1d. Bucket
    # documents by length instead of running a convolution for each token.
    out = torch.empty_like(actual)
    ends = F.pad(cuts[:, 1:], (0, 1), value=True)
    lengths = torch.where(ends, rel+1, 0)
    kernel = layer.weight.flip(0).T[:, None]
    for width in range(1, t+1):
        batch, last = torch.where(lengths == width)
        idx = last[:, None] + torch.arange(1-width, 1)
        z = x[batch[:, None], idx].transpose(1, 2)
        out[batch[:, None], idx] = F.conv1d(F.pad(z, (3, 0)), kernel, groups=d).transpose(1, 2)
    ref = error(actual, out)
    assert ref < 2e-6
    probe = x.detach().clone()
    probe[:, :5] += 33.
    changed = layer(probe, rel)
    affected = cuts[:, 5:].cumsum(-1) > 0
    cross = error(actual[:, 5:][affected], changed[:, 5:][affected])
    grad = torch.autograd.grad(actual[:, 5:][affected].sum(), x)[0]
    assert cross == 0. and grad[:, :5].count_nonzero() == 0
    assert (actual[:, 5:][~affected] != changed[:, 5:][~affected]).any()
    return dict(layouts=n, conv1d_max=ref, cross_bos=cross, cross_bos_grad=0., identity=True)


@torch.no_grad()
def hc_checks(m):
    torch.manual_seed(67)
    x = torch.randn(2, 33, 2, m.c.d)
    ps = [torch.linspace(-100, 100, 4097).sigmoid().unsqueeze(-1)]
    count, action = 0, 0.
    for block in m.layers:
        for unit in block.hc:
            read, controls = unit(x)
            p, w0, w1 = controls
            assert read.shape == x[..., 0, :].shape
            assert min(float(w0.min()), float(w1.min())) >= 0.
            ps.append(p.reshape(-1, 1))
            mixed = unit.write(x, controls, torch.zeros_like(read))
            action = max(action, error(unit.matrix(p) @ x, mixed))
            count += 1
    matrix = HyperConnection.matrix(torch.cat(ps))
    row = float((matrix.sum(-1)-1.).abs().max())
    col = float((matrix.sum(-2)-1.).abs().max())
    spectral = float(torch.linalg.svdvals(matrix.double()).amax())
    assert matrix.min() >= 0. and row == col == 0. and spectral <= 1.+1e-6
    assert count == 24 and action <= 1e-6
    return dict(modules=count, samples=len(matrix), row_error=row, column_error=col,
                spectral_norm=spectral, action_error=action)


@torch.no_grad()
def activate_taps(m):
    if m.canon:
        generator = torch.Generator().manual_seed(941)
        for block in m.layers:
            for layer in block.canon:
                assert torch.equal(layer.weight[0], torch.ones_like(layer.weight[0]))
                assert not layer.weight[1:].count_nonzero()
                layer.weight[1:].normal_(std=.065, generator=generator)


@torch.no_grad()
def isolation(m):
    m.eval()
    x, y = sample(2, 137)
    def observe(z):
        prepared = masks(z, None, False)
        h, info = m.features(z, prepared=prepared)
        ptr = info["pointer"]
        p = full_probs(m.head(h), ptr)
        drafts = m.drafts(h, z, prepared)
        return (h, p, ptr["alpha"], ptr["lam"], *drafts,
                *(a["slots"] for a in info["semantic"].values()))
    base = observe(x)
    future = cross = 0.
    for cut in (1, 6, 38, 63, 126):
        z = x.clone()
        z[:, cut:] = (z[:, cut:] + 1031) % V
        test = observe(z)
        future = max(future, *(error(a[:, :cut], b[:, :cut]) for a, b in zip(base, test)))
    for cut in (3, 7, 8, 39, 62, 63, 91, 128):
        z = x.clone()
        z[:, :cut] = (z[:, :cut] + 119) % V
        test = observe(z)
        cross = max(cross, *(error(a[:, cut:], b[:, cut:]) for a, b in zip(base, test)))
    assert future == 0. and cross == 0., (m.name, future, cross)
    assert (base[1].sum(-1)-1.).abs().max() < 1e-6
    assert base[3][x == BOS].count_nonzero() == 0
    relative, _ = masks(x, None, False)
    y[:, 27] = BOS
    y[:, 32] = -100
    counts = []
    for depth in (1, 2):
        bad = (x == BOS)
        if depth == 2:
            bad = bad | F.pad(x[:, :-1] == BOS, (1, 0), value=True)
        bad[:, :depth] = True
        expected = y.masked_fill(bad | (y == BOS), -100)
        labels = draft_targets(y, relative, depth)
        assert torch.equal(labels, expected)
        counts.append(int((labels >= 0).sum()))
    return dict(future=future, cross_bos=cross, future_edits=5, prefix_edits=8,
                draft_depth=m.k, valid_draft_targets=counts[:m.k])


def boundary_gradients(m):
    """Check all shifted embedding paths, including the second use of the tied draft."""
    m.eval()
    x, y = sample(1, 48)
    outputs = []
    handle = m.emb.register_forward_hook(lambda module, args, value: outputs.append(value))
    try:
        prepared = masks(x, None, False)
        h, info = m.features(x, prepared=prepared)
        drafts = m.drafts(h, x, prepared)
    finally:
        handle.remove()
    q = 42
    g = h[:, q, :16].sum() + info["pointer"]["lam"][:, q].sum()
    g = g + sum(d[:, q, :16].sum() for d in drafts)
    grads = torch.autograd.grad(g, outputs, retain_graph=m.k == 2)
    assert all(t[:, :39].count_nonzero() == 0 and t[:, q+1:].count_nonzero() == 0 for t in grads)
    assert all(t[:, 39:q+1].abs().sum() > 0 for t in grads)
    result = dict(embedding_paths=len(outputs), future=0., cross_bos=0.)
    if m.k == 2:
        labels = draft_targets(y, prepared[0], 2)
        loss = F.cross_entropy(m.head(drafts[1]).flatten(0, 1), labels.flatten())
        second_grads = torch.autograd.grad(loss, tuple(m.mtp.parameters()))
        smallest = min(float(g.norm()) for g in second_grads)
        assert smallest > 0. and all(torch.isfinite(g).all() for g in second_grads)
        result["second_only_min_grad"] = smallest
    return result


def cache_error(a, b):
    assert a.pos == b.pos and a.pending is b.pending is None
    assert torch.equal(a.ids, b.ids) and torch.equal(a.start, b.start)
    names = ("kv", "copy_kv", "last_key", "last_alignment", "conv", "streams")
    return max(error(getattr(a, k), getattr(b, k)) for k in names if getattr(a, k) is not None)


def decode_error(a, b):
    assert torch.equal(a.next, b.next)
    diffs = [cache_error(a.cache, b.cache), error(a.last, b.last)]
    for left, right in ((a.one, b.one), (a.two, b.two)):
        if left is not None:
            assert left.pos == right.pos == a.cache.pos and torch.equal(left.start, right.start)
            diffs.append(error(left.kv, right.kv))
    if a.two is not None:
        diffs.append(error(a.last_draft, b.last_draft))
    return max(diffs)


@torch.inference_mode()
def cache_checks(m):
    """Compare direct forward, prefill, token decoding and all legal commit lengths."""
    m.eval()
    torch.manual_seed(711)
    ids = torch.randint(V, (1, 25))
    ids[0, [0, 8, 11, 17, 19, 20]] = BOS
    direct, _ = m(ids)
    h, _ = m.features(ids)
    expected_drafts = m.drafts(h, ids, masks(ids, None, False))
    c = m.make_cache()
    first = m.make_cache(draft=True)
    second = m.make_cache(draft=True) if m.k == 2 else None
    log_probs, first_rows, second_rows = [], [], []
    last = last_d = h.new_zeros(1, 1, m.c.d)
    offset = 0
    for width in (10, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1):
        part = ids[:, offset:offset+width]
        z, info = m.features(part, cache=c)
        log_probs.append(full_probs(m.head(z), info["pointer"]).log())
        one = first.advance(torch.cat((last, z[:, :-1]), 1), part)
        first_rows.append(one)
        if second is not None:
            two = second.advance(torch.cat((last_d, one[:, :-1]), 1), part)
            second_rows.append(two)
        last, last_d = z[:, -1:], one[:, -1:]
        offset += width
        if c.conv is not None and part[0, -1].item() == BOS:
            assert c.ordered_taps()[..., :2, :].count_nonzero() == 0
    assert offset == ids.size(1)
    incremental = error(direct, torch.cat(log_probs, 1))
    first_diff = error(expected_drafts[0], torch.cat(first_rows, 1))
    second_diff = error(expected_drafts[1], torch.cat(second_rows, 1)) if second is not None else 0.
    full = m.make_cache()
    m.features(ids, cache=full)
    cache_prefill = cache_error(c, full)
    prompt = ids[:, :16]
    width = 1 + m.k
    tile = torch.tensor([[633, BOS, 32]])[:, :width]
    commits = []
    for keep in range(width+1):
        a, b = m.make_cache(), m.make_cache()
        m.features(prompt, cache=a)
        m.features(prompt, cache=b)
        a.begin(width)
        m.features(tile, cache=a)
        a.finish(keep)
        if keep:
            m.features(tile[:, :keep], cache=b)
        diff = cache_error(a, b)
        ea, _ = m(ids[:, 23:], cache=a)
        eb, _ = m(ids[:, 23:], cache=b)
        commits.append(max(diff, error(ea, eb)))
    reference = GreedyState(m, prompt)
    current = reference.single()
    proposals = [reference.single()]
    if m.k == 2:
        proposals.append(reference.single())
    correct = torch.cat(proposals, 1)
    decisions = {}
    for keep in range(m.k+1):
        expected, actual = GreedyState(m, prompt), GreedyState(m, prompt)
        forced = correct.clone()
        if keep < m.k:
            # Even a rejected BOS must be removed from all pointer and ring state.
            forced[:, keep] = BOS
        output = actual.speculate(forced)
        assert torch.equal(output, torch.cat((current, correct[:, :keep]), 1))
        assert actual.accepted == keep and actual.main_calls == 1
        serial = torch.cat([expected.single() for _ in range(keep+1)], 1)
        assert torch.equal(output, serial)
        diff = decode_error(expected, actual)
        assert torch.equal(expected.single(), actual.single())
        decisions[f"accept_{keep}"] = max(diff, decode_error(expected, actual))
    # Also exercise native proposals with no branch-control overrides.
    serial, spec = GreedyState(m, prompt), GreedyState(m, prompt)
    tile = spec.speculate()
    assert torch.equal(tile, torch.cat([serial.single() for _ in range(tile.size(1))], 1))
    decisions["natural"] = decode_error(serial, spec)
    c.reset()
    assert c.pos == 0 and c.ids.eq(MISSING).all() and c.last_key is None and c.streams is None
    assert c.kv.count_nonzero() == c.copy_kv.count_nonzero() == 0
    if c.conv is not None:
        assert c.conv.count_nonzero() == 0
    result = dict(log_probs=incremental, draft1=first_diff, draft2=second_diff,
                  prefill_state=cache_prefill, bos_transactions=commits, branches=decisions)
    greatest = max(incremental, first_diff, second_diff, cache_prefill, *commits, *decisions.values())
    assert greatest <= TOL, (m.name, result)
    return dict(**result, maximum=greatest)


@torch.inference_mode()
def overflow_checks(m):
    """Force actual context exhaustion with a short surviving final document."""
    m.eval()
    prompt, _ = sample(1, m.c.context, seed=111)
    prompt[:, -8] = BOS
    cache, fresh = m.make_cache(), m.make_cache()
    m.features(prompt, cache=cache)
    m.features(prompt[:, -8:], cache=fresh)
    tail = torch.tensor([[45, 99]])
    a, _ = m(tail, cache=cache)
    b, _ = m(tail, cache=fresh)
    diff = max(error(a, b), cache_error(cache, fresh))
    assert cache.pos == 10 and diff <= TOL, (m.name, diff)
    return dict(reclaimed=m.c.context-8, max_error=diff)


def compiler_checks(m):
    """Trace the production step with AOTAutograd. CPU Inductor inference is separate."""
    from torch._dynamo.testing import CompileCounterWithBackend
    torch.compiler.reset()
    m.train()
    x, y = sample(1, 137, 321)
    pack = flex_builder(backend="eager")
    step = pilot.training_graph(m)
    counter = CompileCounterWithBackend("aot_eager")
    run = torch.compile(step, fullgraph=True, dynamic=False, backend=counter)
    m.zero_grad(set_to_none=True)
    torch.manual_seed(333)
    ref_loss, ref_slots, ref_stats = step(x, y, masks(x, None, False))
    ref_loss.backward()
    grads = {k: v.grad.clone() for k, v in m.named_parameters()}
    m.zero_grad(set_to_none=True)
    prepared = masks(x, None, False, pack)
    torch.manual_seed(333)
    loss, slots, stats = run(x, y, prepared)
    loss.backward()
    loss_error = error(loss, ref_loss)
    counters_error = error(stats, ref_stats) / y.numel()
    gradient_error = max(error(v.grad, grads[k]) for k, v in m.named_parameters())
    disagreements = sum(int((slots[k] != ref_slots[k]).sum()) for k in slots)
    assert max(loss_error, counters_error, gradient_error) <= TOL and not disagreements, (
        m.name, loss_error, counters_error, gradient_error, disagreements)
    del grads
    # Change document positions without changing shape. There must be no second frame.
    m.zero_grad(set_to_none=True)
    shifted = x.clone()
    shifted[:, 22] = BOS
    second, _, _ = run(shifted, y, masks(shifted, None, False, pack))
    second.backward()
    assert counter.frame_count == 1 and torch.isfinite(second)
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
    m.zero_grad(set_to_none=True)
    torch.compiler.reset()
    return dict(backend="aot_eager", fullgraph=True, training=True, frames=counter.frame_count,
                sequence=x.size(1), flex_vs_sdpa_loss=loss_error, counters_error=counters_error,
                gradient_error=gradient_error, slot_disagreements=disagreements, backward=True)


def gradient_family(key):
    if key.startswith("mtp."):
        return "shared_mtp"
    if not key.startswith("layers."):
        return None
    if ".canon." in key:
        return "canon"
    if ".output_gate." in key:
        return "gate"
    if ".qn." in key or ".kn." in key:
        return "qk_norm"
    if ".hc." in key:
        return "mhc"
    return None


def train_full(m):
    """Twelve full-context steps with the actual production optimizer and objective."""
    m.train()
    opt = optimizer(m, DEVICE)
    params = dict(m.named_parameters())
    optim_params = [p for group in opt.param_groups for p in group["params"]]
    assert len(optim_params) == len(params)
    assert {id(p) for p in optim_params} == {id(p) for p in params.values()}
    assert len([p for g in opt.muon.param_groups for p in g["params"]]) == 60
    step_fn = pilot.training_graph(m)
    stats, history = [], []
    hits = torch.zeros(m.c.sem_heads, m.c.sem_side**2, dtype=torch.int64)
    families = {name: gradient_family(name) for name in params}
    watched = {name: p for name, p in params.items() if families[name]}
    minima = {}
    groups = sorted(set(families.values()) - {None})
    adam_before = m.mtp.fuse.weight.detach().clone()
    muon_before = m.layers[0].q.weight.detach().clone()
    elapsed = 0.
    torch.manual_seed(8401)
    for i in range(12):
        x, y = sample(1, m.c.context, 812+i)
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = pilot.schedule_factor(i+1, 12) * ADAM_PEAK * group["mult"]
        loss, slots, counters = step_fn(x, y, masks(x, None, None))
        grad_norm = pilot.update(m, opt, loss, slots, y, DEVICE)
        elapsed += time.monotonic() - start
        assert torch.isfinite(counters).all() and torch.isfinite(loss) and 0. < grad_norm < math.inf
        assert all(p.grad is not None for p in params.values())
        # The global norm in update() already requires every gradient to be finite.
        # Check every trainable tensor of every new unit after clipping as well.
        for key, p in watched.items():
            value = float(p.grad.norm())
            assert 0. < value < math.inf, (m.name, key, i, value)
            family = families[key]
            minima[family] = min(minima.get(family, value), value)
        for idx in slots.values():
            a = idx.permute(2, 0, 1, 3).reshape(hits.size(0), -1)
            hits.scatter_add_(1, a, torch.ones_like(a))
        stats.append(counters.tolist())
        history.append(dict(step=i+1, objective=float(loss.detach()), gradient_norm=float(grad_norm)))
        del loss, slots, counters
    assert (m.mtp.fuse.weight != adam_before).any() and (m.layers[0].q.weight != muon_before).any()
    assert all(torch.isfinite(p).all() for p in params.values())
    assert all(int(s["step"]) == 12 for s in opt.muon.state.values())
    assert all(int(s["step"]) == 12 for s in opt.adamw.state.values())
    opt.zero_grad(set_to_none=True)
    return dict(steps=12, tokens=12*m.c.context, context=m.c.context, batch=1,
                history=history, seconds=elapsed, tok_s=12*m.c.context/elapsed,
                min_gradients=minima, watched_tensors={g: list(families.values()).count(g) for g in groups},
                attention=dict(attn="sdpa", fallback=None), muon_matrices=60,
                adamw_tensors=len(opt.adamw.state), all_parameters_finite=True,
                semantic_dead=dict(union=float((hits == 0).float().mean())),
                draft_losses=[s[5:] for s in (torch.tensor(stats)/m.c.context).tolist()])


@torch.inference_mode()
def chunk_checks(name):
    """Second seed and uneven prefill partitions, including a one-token final tile."""
    torch.manual_seed(732)
    m = Model(name).eval()
    activate_taps(m)
    result = {}
    for length in (64, 128, 255, 513):
        x, _ = sample(1, length, 810+length)
        x[:, length//2] = BOS
        a, b = m.make_cache(), m.make_cache()
        expected, _ = m(x, cache=a)
        bounds = [0, length//2-1, length//2+2, length-1, length]
        parts = [m(x[:, lo:hi], cache=b)[0] for lo, hi in zip(bounds, bounds[1:])]
        logp, state = error(expected, torch.cat(parts, 1)), cache_error(a, b)
        assert max(logp, state) <= TOL, (name, length, logp, state)
        result[str(length)] = dict(log_probs=logp, cache=state)
    return result


def bf16_checks(m):
    """A second training graph checks the autocast dtype path used by the pilot."""
    from torch._dynamo.testing import CompileCounterWithBackend
    torch.compiler.reset()
    m.train()
    m.zero_grad(set_to_none=True)
    pack = flex_builder(backend="eager")
    x, y = sample(2, 137, 932)
    prepared = masks(x, None, False, pack)
    counter = CompileCounterWithBackend("eager")
    run = torch.compile(pilot.training_graph(m), backend=counter, fullgraph=True, dynamic=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _, counters = run(x, y, prepared)
    loss.backward()
    assert counter.frame_count == 1 and torch.isfinite(loss) and torch.isfinite(counters).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    m.zero_grad(set_to_none=True)
    torch.compiler.reset()
    return dict(loss=float(loss.detach()), frames=counter.frame_count,
                autocast="bfloat16", backend="eager", gradients_finite=True)
