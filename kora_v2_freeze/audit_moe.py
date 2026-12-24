"""Independent design, optimizer, controller and transaction checks for Step 17."""

from __future__ import annotations

import copy
import hashlib
import math
from unittest.mock import patch

import torch
import torch.nn.functional as F

import pilot_v11_kora_v3_moe_freeze as pilot
from audit_models import error, fingerprint, sample
from audit_protocol import rejects
from v11_contract import EXPECTED, EXPERTS, NAMES
from v11_core import BOS, masks
from v11_dispatch import histogram, initial_capacity, select_dispatch, tile_geometry
from v11_models import Config, Model
from v11_moe import RoutedExperts, selection
from v11_optim import ADAM_PEAK, Muon, muon_multiplier, optimizer, polar5

CPU = torch.device("cpu")


def reduced_config():
    return Config(
        d=64,
        ff=128,
        context=64,
        bi=257,
        tri=263,
        mem=8,
        sem_heads=2,
        sem_side=8,
        sem_key=8,
        sem_value=16,
        chunk_tokens=64,
    )


def manual_balance(counts, ema, bias):
    if not sum(counts):
        return ema, bias
    load = torch.tensor(
        [max(-1.0, min(4.0, 12 * c / sum(counts) - 1.0)) for c in counts], dtype=torch.float64
    )
    new = 0.85 * ema.double() + 0.15 * load
    b = bias.double() - 0.025 * (2 * new).tanh()
    return new.float(), (b - b.mean()).clamp(-6.0, 6.0).float()


@torch.no_grad()
def design_checks(m):
    c = m.c
    index = NAMES.index(m.name)
    expected = [2304] * 2 + [1152] * 6 + [1104, 1056, 2256, 2256]
    r = 576
    sites = tuple(range(2, 10))
    assert m.partial == m.balanced == m.normuon == m.cwd == (index != 0)
    assert (m.fast is not None) == (index == 2)
    assert m.local_layers == ((0, 1, 2, 4, 5, 6, 8, 9, 10) if index == 3 else ())
    assert m.window == (256 if index == 3 else None)
    assert m.k == int(index != 4)
    assert (m.mtp is None) == (index == 4)
    assert all(b.partial == m.partial for b in m.layers)
    assert m.sites == sites and m.routed_width == r
    assert (c.layers, c.d, c.heads, c.kv, c.head, c.context, c.theta) == (
        12,
        512,
        8,
        4,
        64,
        1024,
        50000,
    )
    assert c.readers == (3, 6, 9) and c.static_layers == (1, 10)
    assert c.vocab == 16384 and m.emb.num_embeddings == 16385 and m.streams == 2
    assert m.gated and m.relu2 and m.canon and m.mhc and not m.unet
    assert m.sem_mode == "xor" and m.bank.u.shape == (4, 64, 16)
    assert m.pointer.guard and m.pointer.witness is not None and m.pointer.confidence.requires_grad
    assert len(m.depth) == 11 and len(m.semantic) == 3 and len(m.memory.tables) == 2
    if m.k:
        assert m.mtp.block.up.weight.shape == (3072, 512)
        assert m.mtp.block.down.weight.shape == (512, 1536)
    else:
        assert not any(n.startswith("mtp.") for n in m.state_dict())
    assert tuple(m.emb.weight.shape) == (16385, 512)
    assert all(p.requires_grad for p in m.parameters())
    named = dict(m.named_parameters())
    opt = optimizer(m, CPU)
    adam, muon = opt.adamw.param_groups, opt.muon.param_groups
    adam_ids = {id(p) for g in adam for p in g["params"]}
    muon_ids = {id(p) for g in muon for p in g["params"]}
    sink = opt.sinkhorn.param_groups if opt.sinkhorn else []
    sink_ids = {id(p) for g in sink for p in g["params"]}
    owned = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(owned) == len(set(owned)) == len(named)
    assert set(owned) == {id(p) for p in named.values()}
    assert all(g["weight_decay"] == 0 for g in adam if any(p.ndim <= 1 for p in g["params"]))
    assert all(g["cwd"] == g["normuon"] == m.balanced for g in muon)
    if m.balanced:
        assert sink_ids == {id(m.emb.weight), *(id(x.weight) for x in m.memory.tables)}
        assert [g["mult"] for g in sink] == [1, 5]
        assert [g["lr"] for g in sink] == [0.0004, 0.002]
        assert all(g["gamma"] == 0.98 and g["momentum"] == 0.95 and g["weight_decay"] == 0 for g in sink)
    else:
        assert not sink_ids and id(m.emb.weight) in adam_ids
    assert len(muon_ids) == 60 + 2 * len(sites)
    for group in muon:
        for p in group["params"]:
            rows, cols = p.shape[-2:]
            assert group["mult"] == 0.02 / ADAM_PEAK * math.sqrt(max(1.0, rows / cols))
    inactive = 0
    trunk = hashlib.sha256()
    for k, p in m.state_dict().items():
        if k.startswith(("fast.", "mtp.")) or k in ("layers.10.post.weight", "layers.11.post.weight"):
            continue
        trunk.update(k.encode())
        trunk.update(p.contiguous().numpy().tobytes())
    observations = []
    m.train()
    g = torch.Generator().manual_seed(411)
    z = F.rms_norm(torch.randn(1, 384, 512, generator=g), (512,), eps=1e-5)
    for i, block in enumerate(m.layers):
        assert len(block.hc) == len(block.canon) == 2
        assert block.qn.weight.shape == block.kn.weight.shape == (64,)
        assert block.output_gate.weight.shape == (8, 512)
        assert tuple(block.up.weight.shape) == (expected[i], 512)
        assert tuple(block.down.weight.shape) == (512, expected[i])
        assert all(
            id(a.weight) in muon_ids for a in (block.up, block.down, block.q, block.kv, block.out)
        )
        shared = block.mlp(z)
        assert torch.equal(
            shared, F.linear(F.relu(F.linear(z, block.up.weight)).square(), block.down.weight)
        )
        out = shared
        if i in sites:
            e = block.experts
            assert tuple(e.up.shape) == (12, r, 512) and tuple(e.down.shape) == (12, 512, r)
            assert id(e.up) in muon_ids and id(e.down) in muon_ids
            assert e.router.bias is None and e.router.weight.shape == (12, 512)
            assert id(e.router.weight) in adam_ids and 0 < float(e.router.weight.std()) < 0.002
            assert not e.bias.count_nonzero() and not e.ema.count_nonzero()
            assert set(dict(e.named_buffers())) == {"bias", "ema"}
            inactive += 10 * (e.up[0].numel() + e.down[0].numel())
            out, info = e(z, shared)
            assert info["counts"].sum() == 2 * z.shape[1]
        else:
            assert block.experts is None
        observations.append(float(out.square().mean().sqrt()))
    stored = sum(p.numel() for p in named.values())
    assert (stored, stored - inactive) == EXPECTED[m.name][:2]
    taps, inputs, hooks = {}, {}, []
    for i in sites:
        b = m.layers[i]
        hooks.append(
            b.canon[1].register_forward_hook(lambda mod, args, value, i=i: taps.update({i: value}))
        )
        hooks.append(
            b.experts.register_forward_pre_hook(lambda mod, args, i=i: inputs.update({i: args[0]}))
        )
    try:
        x, y = sample(2, 97)
        y[:, [4, 19, 31]] = -100
        y[:, 28] = BOS
        before = {k: v.clone() for k, v in m.named_buffers()}
        loss, info = m(x, y)
        assert len(taps) == len(inputs) == len(sites) and all(taps[i] is inputs[i] for i in sites)
        assert all(torch.equal(v, before[k]) for k, v in m.named_buffers())
        main, base_loss, *other = info["loss_parts"].unbind()
        assert len(other) == len(info["draft_losses"]) == m.k
        objective = main + 0.08 * base_loss
        assert torch.equal(loss, objective + 0.30 * other[0] if m.k else objective)
        for i in sites:
            module = m.layers[i].experts
            raw = F.linear(taps[i].flatten(0, 1), module.router.weight)
            ids = torch.argsort(raw, descending=True, stable=True)[:, :2]
            detail = info["moe"][str(i)]
            assert torch.equal(ids, detail["ids"].reshape(-1, 2))
            assert torch.equal(raw.gather(1, ids).softmax(-1), detail["probs"].reshape(-1, 2))
    finally:
        for hook in hooks:
            hook.remove()
    return dict(
        widths=expected,
        expert_width=r,
        sites=sites,
        shared_trunk_sha=trunk.hexdigest(),
        embedding_sha=fingerprint(m.emb),
        draft_sha=fingerprint(m.mtp) if m.k else None,
        optimizer_partitions={k: sum(len(g["params"]) for g in v.param_groups) for k, v in opt.parts.items()},
        unique_parameters=len(owned), draft_applicable=bool(m.k),
        state_sha=fingerprint(m),
        layer_rms=observations,
        initial_rms=math.sqrt(sum(v * v for v in observations) / len(observations)),
        post_canon_sites=len(inputs),
        loss_free=True,
        physical_muon_matrices=60 + 24 * len(sites),
        router_adamw=len(sites),
        inactive=inactive,
    )


def controller_checks():
    torch.manual_seed(412)
    experts = RoutedExperts(32, 16, 0.01)
    x = torch.randn(96, 32, requires_grad=True)
    with torch.no_grad():
        experts.router.weight.zero_()
    ids, p, _ = selection(x, experts.router.weight, experts.bias)
    assert torch.equal(ids, torch.tensor([0, 1]).expand_as(ids)) and (p == 0.5).all()
    # Do not fake a tie with an epsilon offset. One ULP higher must win.
    with torch.no_grad():
        experts.bias[:] = 1.0
        experts.bias[11] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
    ids, p, _ = selection(x, experts.router.weight, experts.bias)
    assert torch.equal(ids, torch.tensor([11, 0]).expand_as(ids))
    with torch.no_grad():
        experts.router.weight.normal_(std=0.002)
        experts.bias.zero_()
        experts.bias[[3, 7]] = torch.tensor([3.0, 5.0])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, info = experts(x, torch.zeros_like(x))
    out.square().sum().backward()
    assert info["probs"].dtype == torch.float32 and experts.router.weight.grad.abs().sum() > 0
    assert (info["ids"] == torch.tensor([7, 3])).all()
    raw = F.linear(x.detach(), experts.router.weight.detach())
    assert torch.equal(raw[:, [7, 3]].softmax(1), info["probs"])
    assert experts.up.grad[[0, 1, 2, 4, 5, 6, 8, 9, 10, 11]].count_nonzero() == 0
    assert experts.down.grad[[3, 7]].abs().sum() > 0
    valid = torch.arange(len(x)) % 3 != 0
    ids = info["ids"].clone()
    ids[~valid] = torch.tensor([0, 1])
    counts = histogram(ids, 12, valid)
    assert counts.tolist() == [0, 0, 0, 64, 0, 0, 0, 64, 0, 0, 0, 0]
    assert torch.equal(
        counts, histogram(ids[:37], 12, valid[:37]) + histogram(ids[37:], 12, valid[37:])
    )
    before = experts.bias.clone()
    target_ema, target_bias = manual_balance(counts.tolist(), experts.ema, before)
    experts.after_step(ids, valid)
    peak = max(error(experts.bias, target_bias), error(experts.ema, target_ema))
    assert peak < 1e-6 and bool((experts.bias[[3, 7]] < before[[3, 7]]).all())
    old = fingerprint(experts)
    experts.after_step(ids, valid & False)
    assert old == fingerprint(experts)
    experts.eval().after_step(ids, valid)
    assert old == fingerprint(experts)
    saved = copy.deepcopy(experts.state_dict())
    with torch.no_grad():
        experts.bias.zero_()
        experts.ema.zero_()
    experts.load_state_dict(saved, strict=True)
    assert old == fingerprint(experts)
    experts.train()
    for _ in range(600):
        experts.commit(counts)
    assert experts.bias.abs().max() == 6 and experts.ema.isfinite().all()
    return dict(
        tie=[0, 1],
        one_ulp_winner=11,
        valid_assignments=int(counts.sum()),
        peak=peak,
        no_bias_in_probabilities=True,
        skipped_empty=True,
        eval_frozen=True,
        clipped=True,
        persistent_buffers=True,
        zero_hit_gradients=True,
    )


def polar_checks():
    """Compare every physical expert with its own 2D reference, including momentum and decay."""
    g = torch.Generator().manual_seed(413)
    results = []
    for rows, cols in ((576, 512), (512, 576)):
        stack = torch.nn.Parameter(torch.randn(12, rows, cols, generator=g) / math.sqrt(cols))
        ref = torch.nn.Parameter(stack.detach().clone())
        group = dict(lr=ADAM_PEAK * muon_multiplier(rows, cols), weight_decay=0.03)
        batch_opt = Muon([dict(params=[stack], **group)])
        singles = [torch.nn.Parameter(x.clone()) for x in ref.detach().unbind()]
        individual = [Muon([dict(params=[p], **group)]) for p in singles]
        peak = 0.0
        for step in (0, 1):
            grads = torch.randn(stack.shape, generator=g)
            grads[4].zero_()
            if step:
                grads[::3].zero_()
            else:
                grads[1] *= 10000.0
                grads[2] *= 0.0001
            polar = polar5(grads)
            independent = torch.stack([polar5(t) for t in grads.unbind()])
            peak = max(peak, error(polar, independent))
            assert torch.equal(polar, independent) and not polar[4].count_nonzero()
            stack.grad = grads
            batch_opt.step()
            for p, opt, grad in zip(singles, individual, grads.unbind(), strict=True):
                p.grad = grad
                opt.step()
            separate = torch.stack(singles)
            peak = max(peak, error(stack, separate))
            assert torch.equal(stack, separate), (rows, cols, peak)
            buf = batch_opt.state[stack]["momentum_buffer"]
            assert torch.equal(
                buf,
                torch.stack(
                    [
                        o.state[p]["momentum_buffer"]
                        for p, o in zip(singles, individual, strict=True)
                    ]
                ),
            )
        assert not torch.equal(ref[4], stack[4])
        results.append(
            dict(
                rows=rows,
                cols=cols,
                matrices=12,
                steps=2,
                maximum=peak,
                peak_lr=group["lr"],
                inactive_decay=True,
                momentum_exact=True,
            )
        )
    return dict(maximum=max(v["maximum"] for v in results), cases=results)


def transaction_checks():
    """Force actual overflow in every MoE layer and compare the entire replay to a clean step."""
    torch.manual_seed(414)
    m = Model("E1", reduced_config()).train()
    with torch.no_grad():
        for i in m.sites:
            ex = m.layers[i].experts
            ex.bias[(i + 2) % 12] = 4.0
            ex.bias[(i + 5) % 12] = 3.0
    x, y = sample(2, 64, 477)
    y[:, 1::9] = -100
    y[:, 8] = BOS
    valid = (y >= 0) & (y != BOS)
    prepared = masks(x, None, False)
    original = copy.deepcopy(m)
    plan = select_dispatch(m, CPU, x.numel(), request="auto")
    assert plan["path"] == "tiled" and plan["fallback"] and plan["preflight"] is None
    plan = select_dispatch(m, CPU, x.numel(), request="padded")
    assert initial_capacity(12288) == 2560 and plan["capacity"] < x.numel()
    rejects(RuntimeError, select_dispatch, m, CPU, x.numel(), request="grouped")
    rejects(ValueError, m.configure_dispatch, "grouped")
    rejects(ValueError, select_dispatch, m, CPU, x.numel(), request="exact", compile_model=True)
    opt = optimizer(m, CPU)
    clean_opt = optimizer(original, CPU)
    initial = fingerprint(m)
    gen = torch.get_rng_state()
    compiled = torch.compile(
        pilot.training_graph(m), backend="eager", fullgraph=True, dynamic=False
    )
    result, retries, discarded = pilot.attempt(m, compiled, x, y, prepared, plan)
    post_retry_rng = torch.get_rng_state()
    assert retries == 1 and discarded == len(m.sites) * EXPERTS * plan["capacity"]
    assert fingerprint(m) == initial and not opt.adamw.state and not opt.muon.state
    torch.set_rng_state(gen)
    expected, n, work = pilot.attempt(
        original, pilot.training_graph(original), x, y, prepared, dict(path="exact")
    )
    assert not n and not work and torch.equal(post_retry_rng, torch.get_rng_state())
    loss, slots, stats, rows = result
    assert torch.equal(loss, expected[0]) and torch.equal(stats, expected[2])
    assert torch.equal(rows, expected[3]) and all(
        torch.equal(v, expected[1][k]) for k, v in slots.items()
    )
    assert (rows[:, :12].sum(1) == 2 * valid.sum()).all()
    assert bool((rows[:, :12].count_nonzero(dim=1) == 2).all())
    emab = {
        i: manual_balance(rows[j, :12].tolist(), m.layers[i].experts.ema, m.layers[i].experts.bias)
        for j, i in enumerate(m.sites)
    }
    events = []

    def observe():
        assert fingerprint(m) == initial
        events.append("step")
        real_step()

    def commit(*args):
        assert events == ["step"]
        events.append("commit")
        real_commit(*args)

    real_step, real_commit = opt.step, m.commit_counts
    with patch.object(opt, "step", observe), patch.object(m, "commit_counts", commit):
        pilot.update(m, opt, loss, slots, y, CPU, rows)
    pilot.update(original, clean_opt, expected[0], expected[1], y, CPU, expected[3])
    assert fingerprint(m) == fingerprint(original) and events == ["step", "commit"]
    assert all(
        torch.equal(p.grad, q.grad)
        for p, q in zip(m.parameters(), original.parameters(), strict=True)
    )
    for i in m.sites:
        e = m.layers[i].experts
        assert max(error(e.ema, emab[i][0]), error(e.bias, emab[i][1])) < 1e-6
    unchanged = fingerprint(m)
    zero = pilot.update(m, opt, loss, slots, torch.full_like(y, -100), CPU, rows)
    assert not float(zero) and fingerprint(m) == unchanged
    opt.zero_grad()
    bad = rows.clone()
    bad[0, 12] = 1
    rejects(RuntimeError, pilot.update, m, opt, loss, slots, y, CPU, bad)
    assert fingerprint(m) == unchanged
    opt.zero_grad()
    with patch.object(opt, "step", side_effect=RuntimeError("injected optimizer failure")):
        bad_loss, bad_slots, _, bad_rows = pilot.attempt(m, compiled, x, y, prepared, plan)[0]
        rejects(RuntimeError, pilot.update, m, opt, bad_loss, bad_slots, y, CPU, bad_rows)
    assert fingerprint(m) == unchanged
    opt.zero_grad()
    nan_loss = next(m.parameters()).sum() * float("nan")
    rejects(FloatingPointError, pilot.update, m, opt, nan_loss, slots, y, CPU, rows)
    assert fingerprint(m) == unchanged
    # Loss-free buffers and all optimizers survive a real state-dict round trip.
    restored = Model("E1", reduced_config())
    restored.load_state_dict(m.state_dict())
    restored_opt = optimizer(restored, CPU)
    restored_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert fingerprint(restored) == unchanged
    for model, optim in ((restored, restored_opt), (m, opt)):
        torch.manual_seed(838)
        optim.zero_grad()
        model.configure_dispatch("exact")
        batch, _, _ = pilot.attempt(
            model, pilot.training_graph(model), x, y, prepared, dict(path="exact")
        )
        pilot.update(model, optim, batch[0], batch[1], y, CPU, batch[3])
    assert fingerprint(restored) == fingerprint(m)
    torch.compiler.reset()
    return dict(
        sites=len(m.sites),
        retries=retries,
        discarded_candidate_rows=discarded,
        accepted_positions=x.numel(),
        valid_targets=int(valid.sum()),
        events=events,
        dropped=0,
        identical_gradients=True,
        identical_state=True,
        rng_exact=True,
        failure_frozen=True,
        nonfinite_frozen=True,
        checkpoint_continuation_exact=True,
    )


def batched_checks(m):
    """Use one real two-row graph, including both rows in the same expert workspace.

    Autograd is enabled to bypass the row-canonical inference path. A fixed
    workspace also keeps shape-dependent GEMM reductions constant.
    """
    m.eval()
    m.configure_dispatch("padded", 256)
    x, _ = sample(2, 128, seed=1311)

    def evaluate(tokens):
        h, info = m.features(tokens)
        logits = m.head(h)
        items = [h, logits, info["pointer"]["lam"], info["pointer"]["alpha"]]
        for detail in info["moe"].values():
            assert detail["counts"].sum() == 2 * tokens.numel()
            assert not bool(detail["overflow"])
            items.extend((detail["ids"], detail["probs"], detail["margin"]))
        items.extend(v["slots"] for v in info["semantic"].values())
        return [v.detach() for v in items]

    try:
        base = evaluate(x)
        single = evaluate(x[:1])
        alone = max(error(a[:1], b) for a, b in zip(base, single, strict=True))
        altered = x.clone()
        altered[1] = torch.arange(128) % 3
        neighbor = evaluate(altered)
        cross = max(error(a[0], b[0]) for a, b in zip(base, neighbor, strict=True))
        altered = x.clone()
        altered[:, 48:] = (altered[:, 48:] + 35) % BOS
        tail = evaluate(altered)
        future = max(error(a[:, :48], b[:, :48]) for a, b in zip(base, tail, strict=True))
        altered = x.clone()
        altered[:, :63] = (altered[:, :63] + 91) % BOS
        prefix = evaluate(altered)
        bos = max(error(a[:, 63:], b[:, 63:]) for a, b in zip(base, prefix, strict=True))
        assert max(alone, cross, future, bos) == 0.0, (m.name, alone, cross, future, bos)
        seen = []
        handle = m.emb.register_forward_hook(lambda module, args, value: seen.append(value))
        try:
            h, info = m.features(x)
        finally:
            handle.remove()
        score = h[0, 68, :13].sum() + info["pointer"]["lam"][0, 68]
        (g,) = torch.autograd.grad(score, seen)
        assert not g[1].count_nonzero() and not g[0, :63].count_nonzero()
        assert not g[0, 69:].count_nonzero() and g[0, 63:69].count_nonzero()
        return dict(
            batch=2,
            length=128,
            future=future,
            cross_bos=bos,
            cross_row=cross,
            alone_vs_batch=alone,
            gradient_leakage=0.0,
            router_sites=len(m.sites),
        )
    finally:
        m.configure_dispatch("exact")


def sustained_collapse():
    """End-to-end switching test, including real optimizer and per-layer EMA commits."""
    import numpy as np

    from v11_data import PackedSchedule

    torch.manual_seed(9402)
    m = Model("E2", reduced_config())
    with torch.no_grad():
        for i in m.sites:
            ex = m.layers[i].experts
            ex.bias[i % 12] = 4.0
            ex.bias[(i + 2) % 12] = 5.0
    docs = [np.arange(89, 217, dtype=np.uint16) for _ in range(5)]
    schedule = PackedSchedule({"fixture": docs}, 2, context=64)
    result = pilot.train(m, schedule, CPU, False, dispatch="padded")
    t, h = result["dispatch"], result["moe_health"]
    tiles, height = tile_geometry(2 * 128)
    assert t["path"] == "padded" and t["layout"] == "tiled"
    assert t["capacity_changes"] == [
        dict(after_step=2, layout="tiled", tiles=tiles, rows_per_tile=height)
    ]
    assert [step["retries"] for step in result["history"]] == [1, 1] + [0] * (schedule.steps - 2)
    assert h["dropped"] == 0 and h["valid_assignments"] == 2 * 8 * schedule.tokens
    assert h["executed_rows"] == 8 * (2 * 256 + (schedule.steps - 2) * tiles * height)
    assert h["discarded_candidate_rows"] == 2 * 8 * 12 * initial_capacity(128)
    assert h["dead_after_warmup"] == 80 and h["review_required"]
    assert all(abs(q["max_mean"] - 6.0) < 1e-8 for q in h["layers"].values())
    return dict(
        steps=schedule.steps,
        layout=t["layout"],
        retries=h["retries"],
        dropped=h["dropped"],
        valid_assignments=h["valid_assignments"],
        executed_rows=h["executed_rows"],
        review_required=h["review_required"],
    )
