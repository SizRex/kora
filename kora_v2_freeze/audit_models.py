"""Adversarial document boundaries, draft alignment and numerical invariants."""

from __future__ import annotations

import hashlib
import math
from itertools import pairwise

import torch
import torch.nn.functional as F

import pilot_v11_kora_v3_moe_freeze as pilot
from v11_cache import GreedyState
from v11_core import BOS, MISSING, V, flex_builder, full_probs, masks
from v11_frontier import CanonConv, HyperConnection
from v11_models import Model, draft_targets

DEVICE = torch.device("cpu")
SEED = 4829
TOL = 1e-5


def error(a, b):
    if a.shape != b.shape:
        raise AssertionError((a.shape, b.shape))
    d = float((a.detach() - b.detach()).abs().max())
    if not math.isfinite(d):
        raise FloatingPointError("nonfinite error")
    return d


def sample(batch, t, seed=190):
    """Repeated random motifs, short documents, consecutive BOS and long runs."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    template = torch.randint(V, (batch, 97), generator=g)
    x = template[:, torch.arange(t) % 97].clone()
    corrupt = torch.rand(batch, t, generator=g) < 0.17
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


def canon_reference():
    """Exhaust all 256 possible internal BOS layouts for a nine-token row."""
    torch.manual_seed(287)
    n, t, d = 256, 9, 17
    layer = CanonConv(d)
    x = torch.randn(n, t, d, requires_grad=True)
    bits = torch.arange(n)[:, None].bitwise_right_shift(torch.arange(t - 1)) & 1
    cuts = F.pad(bits.bool(), (1, 0), value=True)
    ids = torch.where(cuts, BOS, 13)
    rel, _ = masks(ids, None, False)
    assert torch.equal(layer(x, rel), x)
    with torch.no_grad():
        layer.weight[1:].normal_(std=0.25)
    actual = layer(x, rel)
    # Independent reference per document using grouped PyTorch conv1d. Bucket
    # documents by length instead of running a convolution for each token.
    out = torch.empty_like(actual)
    ends = F.pad(cuts[:, 1:], (0, 1), value=True)
    lengths = torch.where(ends, rel + 1, 0)
    kernel = layer.weight.flip(0).T[:, None]
    for width in range(1, t + 1):
        batch, last = torch.where(lengths == width)
        idx = last[:, None] + torch.arange(1 - width, 1)
        z = x[batch[:, None], idx].transpose(1, 2)
        out[batch[:, None], idx] = F.conv1d(F.pad(z, (3, 0)), kernel, groups=d).transpose(1, 2)
    ref = error(actual, out)
    assert ref < 2e-6
    probe = x.detach().clone()
    probe[:, :5] += 33.0
    changed = layer(probe, rel)
    affected = cuts[:, 5:].cumsum(-1) > 0
    cross = error(actual[:, 5:][affected], changed[:, 5:][affected])
    grad = torch.autograd.grad(actual[:, 5:][affected].sum(), x)[0]
    assert cross == 0.0 and grad[:, :5].count_nonzero() == 0
    assert (actual[:, 5:][~affected] != changed[:, 5:][~affected]).any()
    future = 0.0
    for cut in range(1, t):
        probe = x.detach().clone()
        probe[:, cut:] -= 7.0
        future = max(future, error(actual[:, :cut], layer(probe, rel)[:, :cut]))
    assert future == 0.0
    return dict(
        layouts=n,
        conv1d_max=ref,
        cross_bos=cross,
        cross_bos_grad=0.0,
        future=future,
        future_edits=8 * n,
        identity=True,
    )


@torch.no_grad()
def hc_checks(m):
    torch.manual_seed(67)
    x = torch.randn(2, 33, 2, m.c.d)
    ps = [torch.linspace(-100, 100, 4097).sigmoid().unsqueeze(-1)]
    count, action = 0, 0.0
    for block in m.layers:
        for unit in block.hc:
            read, controls = unit(x)
            p, w0, w1 = controls
            assert read.shape == x[..., 0, :].shape
            assert min(float(w0.min()), float(w1.min())) >= 0.0
            ps.append(p.reshape(-1, 1))
            mixed = unit.write(x, controls, torch.zeros_like(read))
            action = max(action, error(unit.matrix(p) @ x, mixed))
            count += 1
    matrix = HyperConnection.matrix(torch.cat(ps))
    row = float((matrix.sum(-1) - 1.0).abs().max())
    col = float((matrix.sum(-2) - 1.0).abs().max())
    spectral = float(torch.linalg.svdvals(matrix.double()).amax())
    assert matrix.min() >= 0.0 and row == col == 0.0 and spectral <= 1.0 + 1e-6
    assert count == 24 and action <= 1e-6
    return dict(
        modules=count,
        samples=len(matrix),
        row_error=row,
        column_error=col,
        spectral_norm=spectral,
        action_error=action,
    )


@torch.no_grad()
def activate_taps(m):
    if m.canon:
        generator = torch.Generator().manual_seed(941)
        for block in m.layers:
            for layer in block.canon:
                assert torch.equal(layer.weight[0], torch.ones_like(layer.weight[0]))
                assert not layer.weight[1:].count_nonzero()
                layer.weight[1:].normal_(std=0.065, generator=generator)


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
        copy = () if ptr is None else (ptr["alpha"], ptr["lam"])
        return (
            h,
            p,
            *copy,
            *drafts,
            *(a["slots"] for a in info["semantic"].values()),
            *(a[k] for a in info["moe"].values() for k in ("ids", "probs", "margin")),
        )

    base = observe(x)
    future = cross = 0.0
    for cut in (1, 6, 38, 63, 126):
        z = x.clone()
        z[:, cut:] = (z[:, cut:] + 1031) % V
        test = observe(z)
        future = max(
            future, *(error(a[:, :cut], b[:, :cut]) for a, b in zip(base, test, strict=True))
        )
    for cut in (3, 7, 8, 39, 62, 63, 91, 128):
        z = x.clone()
        z[:, :cut] = (z[:, :cut] + 119) % V
        test = observe(z)
        cross = max(
            cross, *(error(a[:, cut:], b[:, cut:]) for a, b in zip(base, test, strict=True))
        )
    alone = neighbor = 0.0
    for i in range(len(x)):
        single = observe(x[i : i + 1])
        edited = x.clone()
        edited[1 - i] = (edited[1 - i] + 217) % V
        other = observe(edited)
        alone = max(alone, *(error(a[i : i + 1], b) for a, b in zip(base, single, strict=True)))
        neighbor = max(neighbor, *(error(a[i], b[i]) for a, b in zip(base, other, strict=True)))
    assert alone == neighbor == 0.0, (m.name, alone, neighbor)
    assert future == 0.0 and cross == 0.0, (m.name, future, cross)
    assert (base[1].sum(-1) - 1.0).abs().max() < 1e-6
    if not m.vanilla:
        assert base[3][x == BOS].count_nonzero() == 0
    relative, _ = masks(x, None, False)
    y[:, 27] = BOS
    y[:, 32] = -100
    counts = []
    for depth in range(1, m.k + 1):
        bad = x == BOS
        bad[:, :depth] = True
        expected = y.masked_fill(bad | (y == BOS), -100)
        labels = draft_targets(y, relative, depth)
        assert torch.equal(labels, expected)
        counts.append(int((labels >= 0).sum()))
    return dict(
        future=future,
        cross_bos=cross,
        cross_row=neighbor,
        alone_vs_batch=alone,
        routed_sites=len(m.sites),
        future_edits=5,
        prefix_edits=8,
        draft_depth=m.k,
        valid_draft_targets=counts[: m.k],
    )


def boundary_gradients(m):
    """Check every path from input embeddings through the main and draft blocks."""
    m.eval()
    x, _ = sample(1, 48)
    outputs = []
    handle = m.emb.register_forward_hook(lambda module, args, value: outputs.append(value))
    try:
        prepared = masks(x, None, False)
        h, info = m.features(x, prepared=prepared)
        drafts = m.drafts(h, x, prepared)
    finally:
        handle.remove()
    q = 42
    g = h[:, q, :16].sum()
    if not m.vanilla:
        g = g + info["pointer"]["lam"][:, q].sum()
    g = g + sum(d[:, q, :16].sum() for d in drafts)
    grads = torch.autograd.grad(g, outputs)
    assert all(t[:, :39].count_nonzero() == 0 and t[:, q + 1 :].count_nonzero() == 0 for t in grads)
    assert all(t[:, 39 : q + 1].abs().sum() > 0 for t in grads)
    result = dict(embedding_paths=len(outputs), future=0.0, cross_bos=0.0)
    return result


def cache_error(a, b):
    assert a.pos == b.pos and a.pending is b.pending is None
    assert torch.equal(a.ids, b.ids) and torch.equal(a.start, b.start)
    names = ("kv", "copy_kv", "last_key", "last_alignment", "conv", "streams", "fast")
    return max(error(getattr(a, k), getattr(b, k)) for k in names if getattr(a, k) is not None)


def decode_error(a, b):
    assert torch.equal(a.next, b.next)
    diffs = [cache_error(a.cache, b.cache), error(a.last, b.last)]
    if a.one is not None:
        assert a.one.pos == b.one.pos == a.cache.pos and torch.equal(a.one.start, b.one.start)
        diffs.append(error(a.one.kv, b.one.kv))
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
    first = m.make_cache(draft=True) if m.k else None
    log_probs, first_rows = [], []
    last = h.new_zeros(1, 1, m.c.d)
    offset = 0
    for width in (10, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1):
        part = ids[:, offset : offset + width]
        z, info = m.features(part, cache=c)
        log_probs.append(full_probs(m.head(z), info["pointer"]).log())
        if first is not None:
            one = first.advance(torch.cat((last, z[:, :-1]), 1), part)
            first_rows.append(one)
        last = z[:, -1:]
        offset += width
        if c.conv is not None and part[0, -1].item() == BOS:
            assert c.ordered_taps()[..., :2, :].count_nonzero() == 0
    assert offset == ids.size(1)
    incremental = error(direct, torch.cat(log_probs, 1))
    first_diff = error(expected_drafts[0], torch.cat(first_rows, 1)) if m.k else None
    full = m.make_cache()
    m.features(ids, cache=full)
    cache_prefill = cache_error(c, full)
    prompt = ids[:, :16]
    width = 1 + m.k
    tile = torch.tensor([[633, BOS, 32]])[:, :width]
    commits = []
    for keep in range(width + 1):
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
    if not m.k:
        state = GreedyState(m, prompt)
        assert not expected_drafts and state.one is None and m.mtp is None
        try:
            m.make_cache(draft=True)
        except ValueError:
            pass
        else:
            raise AssertionError("E4 allocated draft KV")
        assert torch.equal(state.single(), direct[:, 15:16].argmax(-1))
        greatest = max(incremental, cache_prefill, *commits)
        assert greatest <= TOL
        return dict(log_probs=incremental, prefill_state=cache_prefill, bos_transactions=commits,
                    draft=dict(applicable=False), maximum=greatest)
    reference = GreedyState(m, prompt)
    current = reference.single()
    correct = reference.single()
    decisions = {}
    for keep in range(m.k + 1):
        expected, actual = GreedyState(m, prompt), GreedyState(m, prompt)
        forced = correct.clone()
        if keep < m.k:
            # Even a rejected BOS must be removed from all pointer and ring state.
            forced[:, keep] = BOS
        output = actual.speculate(forced)
        assert torch.equal(output, torch.cat((current, correct[:, :keep]), 1))
        assert actual.accepted == keep and actual.main_calls == 1
        serial = torch.cat([expected.single() for _ in range(keep + 1)], 1)
        assert torch.equal(output, serial)
        diff = decode_error(expected, actual)
        assert torch.equal(expected.single(), actual.single())
        decisions[f"accept_{keep}"] = max(diff, decode_error(expected, actual))
    # Also exercise native proposals with no branch-control overrides.
    serial, spec = GreedyState(m, prompt), GreedyState(m, prompt)
    tile = spec.speculate()
    assert torch.equal(tile, torch.cat([serial.single() for _ in range(tile.size(1))], 1))
    decisions["natural"] = decode_error(serial, spec)
    # Explicitly rewind the draft K/V, including a rejected document boundary.
    mark = first.mark()
    draft_before = first.kv.clone()
    new = torch.tensor([[42, BOS]])
    first.advance(last.expand(-1, 2, -1), new)
    first.rewind(mark)
    assert first.pos == mark[0] and torch.equal(first.start, mark[1])
    assert torch.equal(draft_before, first.kv)
    c.reset()
    assert c.pos == 0 and c.ids.eq(MISSING).all() and c.last_key is None and c.streams is None
    assert c.kv.count_nonzero() == 0
    assert c.copy_kv is None if m.vanilla else c.copy_kv.count_nonzero() == 0
    if c.conv is not None:
        assert c.conv.count_nonzero() == 0
    result = dict(
        log_probs=incremental,
        draft1=first_diff,
        prefill_state=cache_prefill,
        bos_transactions=commits,
        branches=decisions,
    )
    greatest = max(incremental, first_diff, cache_prefill, *commits, *decisions.values())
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
    return dict(reclaimed=m.c.context - 8, max_error=diff)


def compiler_checks(m, length=1024, *, flex=False):
    """Trace the production step with AOTAutograd. CPU Inductor inference is separate."""
    from torch._dynamo.testing import CompileCounterWithBackend

    torch.compiler.reset()
    m.train()
    x, y = sample(1, length, 321)
    m.configure_dispatch("tiled")
    pack = flex_builder(backend="eager", window=m.window) if flex else None
    step = pilot.training_graph(m)
    counter = CompileCounterWithBackend("aot_eager")
    run = torch.compile(step, fullgraph=True, dynamic=False, backend=counter)
    m.zero_grad(set_to_none=True)
    torch.manual_seed(333)
    ref_loss, ref_slots, ref_stats, ref_routes = step(x, y, masks(x, None, False))
    ref_loss.backward()
    grads = {k: v.grad.clone() for k, v in m.named_parameters()}
    m.zero_grad(set_to_none=True)
    prepared = masks(x, None, False, pack)
    torch.manual_seed(333)
    loss, slots, stats, routes = run(x, y, prepared)
    loss.backward()
    loss_error = error(loss, ref_loss)
    counters_error = error(stats, ref_stats) / y.numel()
    if m.sites:
        assert torch.equal(routes[:, :12], ref_routes[:, :12])
        assert error(routes, ref_routes) / y.numel() <= TOL
    gradient_error = max(error(v.grad, grads[k]) for k, v in m.named_parameters())
    # The published slot order is canonical in both backends. Compare raw IDs.
    assert all(
        (idx[..., 1:] > idx[..., :-1]).all() for idx in (*slots.values(), *ref_slots.values())
    )
    disagreements = sum(int((slots[k] != ref_slots[k]).sum()) for k in slots)
    assert max(loss_error, counters_error, gradient_error) <= TOL and not disagreements, (
        m.name,
        loss_error,
        counters_error,
        gradient_error,
        disagreements,
    )
    del grads
    # Change document positions without changing shape. There must be no second frame.
    m.zero_grad(set_to_none=True)
    shifted = x.clone()
    shifted[:, 22] = BOS
    second, _, _, _ = run(shifted, y, masks(shifted, None, False, pack))
    second.backward()
    assert counter.frame_count == 1 and torch.isfinite(second)
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
    m.zero_grad(set_to_none=True)
    torch.compiler.reset()
    return dict(
        backend="aot_eager",
        fullgraph=True,
        training=True,
        frames=counter.frame_count,
        sequence=x.size(1),
        attention="FlexAttention" if flex else "SDPA",
        loss_vs_eager_sdpa=loss_error,
        counters_error=counters_error,
        gradient_error=gradient_error,
        slot_disagreements=disagreements,
        backward=True,
    )


def gradient_family(key, m):
    if key.startswith("fast."):
        return key
    if ".experts.router." in key:
        return "router_adamw"
    if ".experts." in key:
        return "routed_experts"
    if ".output_gate." in key:
        return "gated_attention"
    if key.startswith("depth.") and key.endswith(".value_logits"):
        return "valres_intercept"
    if key.startswith("mtp."):
        return "shared_mtp"
    if not key.startswith("layers."):
        return None
    if ".up." in key or ".down." in key:
        return "relu2" if m.relu2 else "swiglu"
    if ".canon." in key:
        return "canon"
    if ".qn." in key or ".kn." in key:
        return "qk_norm"
    if ".hc." in key:
        return "mhc2"
    return None


class SyntheticSchedule:
    """Paired full-length examples with rare repeats, document cuts and no padding."""

    def __init__(self, context, steps=48):
        self.steps = steps
        self.x, self.y = (
            torch.stack(part)
            for part in zip(
                *(sample(1, context, seed=812 + i) for i in range(self.steps)), strict=True
            )
        )
        # Include a long uninterrupted document inside each 1024-token pack.
        # Preserve the shorter boundary fixtures used by the other tests.
        if context == 1024:
            for i in range(self.steps):
                self.x[i, :, 129:717] = self.x[i, :, 129:717].masked_fill(
                    self.x[i, :, 129:717] == BOS, (3141 + i) % V)
                self.y[i, :, 128:716] = self.x[i, :, 129:717]
            assert not (self.x[:, :, 129:717] == BOS).any()
        self.tokens = self.y.numel()
        self.valid = [context] * self.steps
        self.sha256 = hashlib.sha256(
            self.x.numpy().tobytes() + self.y.numpy().tobytes()
        ).hexdigest()

    def get(self, step, device):
        return self.x[step].to(device), self.y[step].to(device)


def train_full(m, inputs, *, steps=48, dispatch="auto"):
    """Inspect gradients and optimizer state around the production train loop."""
    from unittest.mock import patch

    from v11_eval import ValidationProbe

    _, _, val, lengths = inputs
    schedule = SyntheticSchedule(m.c.context, steps)
    probe = ValidationProbe(val, lengths, DEVICE, per_domain=3, prefix=64)
    params = dict(m.named_parameters())
    adam_weight = m.layers[2].experts.router.weight
    adam_before = adam_weight.detach().clone()
    fast_before = {n: p.detach().clone() for n, p in params.items() if n.startswith("fast.")}
    fast_minima, routed_minima, zero_table_steps = {}, {}, []
    state_bytes = {}
    muon_before = m.layers[0].q.weight.detach().clone()
    by_id = {id(p): name for name, p in params.items()}
    active_tensors, group_minima, family_minima = set(), {}, {}
    observations = []
    real_update = pilot.update

    def checked_update(model, opt, loss, slots, y, dev, routes, meter=None):
        i = len(observations)
        if i == 0:
            flat = [id(p) for g in opt.param_groups for p in g["params"]]
            assert len(flat) == len(set(flat)) == len(params)
            assert set(flat) == set(by_id)
            assert sum(len(g["params"]) for g in opt.muon.param_groups) == 60 + 2 * len(model.sites)
        norm = real_update(model, opt, loss, slots, y, dev, routes, meter)
        assert torch.isfinite(loss) and 0.0 < norm < math.inf
        row = {}
        for group in opt.param_groups:
            ps = group["params"]
            key = group["group"]
            if key == "muon":
                key += "_" + "x".join(map(str, group["shape"]))
            assert all(p.grad is not None for p in ps)
            norms = torch.stack(torch._foreach_norm([p.grad for p in ps])).tolist()
            assert all(math.isfinite(x) for x in norms)
            value = math.sqrt(sum(x * x for x in norms))
            if key == "static_engram" and not value:
                # The single document lane can be wholly dropped by the real
                # Static Engram input dropout. Its gradients must then be zero.
                zero_table_steps.append(i + 1)
            else:
                assert 0.0 < value < math.inf, (m.name, key, i)
            group_minima[key] = min(group_minima.get(key, value), value)
            row[key] = value
            for p, magnitude in zip(ps, norms, strict=True):
                name = by_id[id(p)]
                if magnitude > 0.0:
                    active_tensors.add(name)
                if name.startswith("fast."):
                    each = p.grad.abs().tolist()
                    assert min(each) > 0
                    fast_minima[name] = [min(a, b) for a, b in
                                         zip(fast_minima.get(name, each), each, strict=True)]
                if name.endswith((".experts.up", ".experts.down")):
                    per_expert = p.grad.flatten(1).norm(dim=1).tolist()
                    routed_minima[name] = min(routed_minima.get(name, math.inf), *per_expert)
                family = gradient_family(name, m)
                if family:
                    assert magnitude > 0.0, (m.name, name, i)
                    family_minima[family] = min(family_minima.get(family, magnitude), magnitude)
                    if family == "valres_intercept":
                        assert p.grad.count_nonzero() == p.numel(), (m.name, name, i)
        observations.append(row)
        if len(observations) == schedule.steps:
            assert all(int(s["step"]) == schedule.steps for s in opt.muon.state.values())
            assert all(int(s["step"]) == schedule.steps for s in opt.adamw.state.values())
            assert (opt.sinkhorn is not None) == m.balanced
            if opt.sinkhorn:
                assert len(opt.sinkhorn.state) == 3
                assert all(int(s["step"]) == schedule.steps for s in opt.sinkhorn.state.values())
            for key, part in opt.parts.items():
                state_bytes[key] = sum(v.nbytes for s in part.state.values() for k, v in s.items()
                                       if torch.is_tensor(v) and k != "step")
                assert all(v.isfinite().all() for s in part.state.values()
                           for k, v in s.items() if torch.is_tensor(v))
            for p, state in opt.muon.state.items():
                if m.normuon:
                    assert state["row_ema"].dtype == torch.float32
                    assert state["row_ema"].shape == (*p.shape[:-1], 1)
                else:
                    assert "row_ema" not in state
            from v11_costs import storage
            assert sum(state_bytes.values()) == storage(m)["optimizer_moment_bytes"]
        if (i + 1) % 6 == 0 or i == 0:
            print(f"  {m.variant} {dispatch} step {i+1}/{steps}, loss {float(loss.detach()):.5f}", flush=True)
        return norm

    torch.manual_seed(8401)
    with patch.object(pilot, "update", checked_update):
        trained = pilot.train(m, schedule, DEVICE, False, probe=probe, dispatch=dispatch)
    assert set(params) == active_tensors, sorted(set(params) - active_tensors)
    assert (adam_weight != adam_before).any() and (m.layers[0].q.weight != muon_before).any()
    assert all((params[n] != v).all() for n, v in fast_before.items())
    assert len(fast_minima) == (3 if m.fast else 0)
    assert trained["moe_health"]["dropped"] == 0
    assert trained["moe_health"]["valid_assignments"] == 16 * schedule.tokens
    assert trained["dispatch"]["path"] == ("tiled" if dispatch == "auto" else dispatch)
    assert all(torch.isfinite(p).all() for p in params.values())
    assert len(observations) == len(trained["history"]) == schedule.steps
    assert len(trained["validation"]) == min(steps + 1, 21)
    assert not trained["timing_windows"] and trained["first_update_seconds"] > 0
    assert all(pt.get("optimizer_seconds", 1.0) > 0 for pt in trained["history"])
    for p in trained["history"]:
        assert math.isfinite(p["objective"]) and p["objective"] > 0
    return dict(
        **trained,
        context=m.c.context,
        batch=1,
        probe=probe.identity,
        min_gradients=family_minima,
        optimizer_group_min_norm=group_minima,
        optimizer_gradients=observations,
        tensors_with_nonzero_grad=len(active_tensors),
        muon_matrices=60 + 24 * len(m.sites),
        adamw_tensors=len(params) - 60 - 2 * len(m.sites) - 3 * int(m.balanced),
        sinkhorn_tensors=3 * int(m.balanced),
        measured_moment_bytes=state_bytes,
        fast_control_min_abs=fast_minima,
        minimum_expert_gradient_norm=routed_minima,
        static_dropout_steps=zero_table_steps,
        minimum_uninterrupted_span=588,
        trainable_tensors=len(params),
        all_parameters_finite=True,
    )


@torch.inference_mode()
def chunk_checks(name):
    """Second seed and uneven prefill partitions, including a one-token final tile."""
    torch.manual_seed(732)
    m = Model(name).eval()
    activate_taps(m)
    result = {}
    for length in (64, 128, 255, 513):
        x, _ = sample(1, length, 810 + length)
        x[:, length // 2] = BOS
        a, b = m.make_cache(), m.make_cache()
        expected, _ = m(x, cache=a)
        bounds = [0, length // 2 - 1, length // 2 + 2, length - 1, length]
        parts = [m(x[:, lo:hi], cache=b)[0] for lo, hi in pairwise(bounds)]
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
    m.configure_dispatch("cpu_grouped")
    pack = None
    x, y = sample(2, 137, 932)
    prepared = masks(x, None, False, pack)
    counter = CompileCounterWithBackend("aot_eager")
    run = torch.compile(pilot.training_graph(m), backend=counter, fullgraph=True, dynamic=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _, counters, route_stats = run(x, y, prepared)
    loss.backward()
    assert counter.frame_count == 1 and torch.isfinite(loss) and torch.isfinite(counters).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    m.zero_grad(set_to_none=True)
    torch.compiler.reset()
    return dict(
        loss=float(loss.detach()),
        frames=counter.frame_count,
        autocast="bfloat16",
        backend="aot_eager",
        attention="SDPA",
        dispatch="cpu_grouped",
        gradients_finite=True,
    )


@torch.inference_mode()
def rounded_cache_checks(m, *, trained=False):
    """Match CPU BF16 storage to a reference with the same per-write rounding.

    Compare independently sized prefill, incremental and draft transactions.
    No unquantized shadow KV is stored. The FP32 checks remain separate.
    """
    m.eval()
    previous = m.cache_dtype
    m.cache_dtype = torch.bfloat16
    try:
        cases = []
        sizes = [(111, [32, 19, 1, 13, 35, 10, 1])]
        if not trained:
            sizes.append((257, [11, 130, 115, 1]))
        for length, widths in sizes:
            x, _ = sample(1, length, 83 + length)
            full, incremental = m.make_cache(), m.make_cache()
            assert full.kv.dtype == incremental.kv.dtype == torch.bfloat16
            reference = m(x)[0]
            prefill = m(x, cache=full)[0]
            decoded = torch.cat([m(z, cache=incremental)[0] for z in x.split(widths, 1)], 1)
            assert torch.equal(full.kv, incremental.kv), (m.name, length, "trunk")
            if not m.vanilla:
                assert full.copy_kv.dtype == torch.bfloat16
                assert torch.equal(full.copy_kv, incremental.copy_kv), (m.name, length, "pointer")
            case = dict(
                context=length,
                partitions=widths,
                kv_bit_exact=True,
                prefill=error(reference, prefill),
                decode=error(prefill, decoded),
                state=cache_error(full, incremental),
            )
            cases.append(case)
        rollback = cache_checks(m)
        peak = max(
            rollback["maximum"], *(max(z["prefill"], z["decode"], z["state"]) for z in cases)
        )
        assert peak <= TOL, (m.name, peak)
        return dict(
            storage="bfloat16",
            reference="same BF16 write rounding",
            cases=cases,
            rollback=rollback,
            maximum=peak,
        )
    finally:
        m.cache_dtype = previous


@torch.inference_mode()
def full_window_cache(name):
    """Stress hard routing at a real 1024-token boundary and a one-token suffix."""
    torch.manual_seed(9059)
    m = Model(name).eval()
    activate_taps(m)
    x, _ = sample(1, 1024, 7421)
    widths = [13, 127, 129, 117, 127, 127, 383, 1]
    result = {}
    for dtype in (torch.float32, torch.bfloat16):
        m.cache_dtype = dtype
        full, incremental = m.make_cache(), m.make_cache()
        draft = m.make_cache(draft=True) if m.k else None
        h, info = m.features(x, cache=full)
        expect_draft = m.drafts(h, x, masks(x, None, None))
        expected = full_probs(m.head(h), info["pointer"]).log()
        saved_h, saved_d, saved_p = [], [], []
        last = h.new_zeros(1, 1, m.c.d)
        for part in x.split(widths, 1):
            hidden, detail = m.features(part, cache=incremental)
            saved_h.append(hidden)
            saved_p.append(full_probs(m.head(hidden), detail["pointer"]).log())
            if m.k:
                saved_d.append(draft.advance(torch.cat((last, hidden[:, :-1]), 1), part))
            last = hidden[:, -1:]
        diffs = dict(
            trunk=error(full.kv, incremental.kv),
            state=cache_error(full, incremental),
            hidden=error(h, torch.cat(saved_h, 1)),
            log_probs=error(expected, torch.cat(saved_p, 1)),
        )
        if m.k:
            diffs["draft"] = error(expect_draft[0], torch.cat(saved_d, 1))
        else:
            assert not saved_d and not expect_draft
        assert max(diffs.values()) <= TOL, (name, dtype, diffs)
        if dtype == torch.bfloat16:
            assert torch.equal(full.kv, incremental.kv)
            if not m.vanilla:
                assert torch.equal(full.copy_kv, incremental.copy_kv)
        result[str(dtype)] = diffs
    return dict(
        seed=9059,
        partitions=widths,
        context=1024,
        errors=result,
        maximum=max(max(row.values()) for row in result.values()),
    )
