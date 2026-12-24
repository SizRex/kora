"""Independent optimizer oracles, measured state and cold-start rate calibration."""
from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F

from audit_models import DEVICE, error, sample, seeded_model
from v11_optim import (ADAM_PEAK, SINK_GAMMA,
                       BalancedNesterov, Muon, balance_direction, block_polar,
                       cautious_source, optimizer, polar5)


def rms(x):
    return float(x.detach().double().square().mean().sqrt())


@torch.no_grad()
def headwise():
    """Compare shape-batched Q/K/V with explicit polar5 calls on each independent slice."""
    torch.manual_seed(3226)
    report = {}
    m = seeded_model("E1")
    opt = optimizer(m, DEVICE)
    groups = {g["split"]: g for g in opt.muon.param_groups if g["split"]}
    assert len(groups) == 2
    for name, split, sizes in (
        ("q", ((8, 64, 512),), [64] * 8),
        ("kv", ((4, 64, 512), (1, 256, 512)), [64] * 4 + [256]),
    ):
        group = groups[split]
        assert group["params"] == [getattr(layer, name).weight for layer in m.layers]
        assert group["normuon"] and group["cwd"] and group["lr"] == 0.02
        ps = [torch.nn.Parameter(p.detach().clone()) for p in group["params"][:2]]
        muon = Muon([dict(group, params=ps)])
        ema = torch.zeros(2, 512, 1)
        moment = torch.zeros(2, 512, 512)
        maxima = dict(direction=0.0, ema=0.0, weight=0.0, polar_norm_relative=0.0)
        aligned = total = 0
        for index in range(3):
            previous = torch.stack(ps)
            g = torch.randn_like(previous)
            g[:, :64] *= 0.04
            if index == 0:
                g[1, 64:128].zero_()
            for p, grad in zip(ps, g.unbind(), strict=True):
                p.grad = grad
            moment.lerp_(g, 1.0 - 0.95)
            look = torch.lerp(g, moment, 0.95)
            saved = ema.clone()
            direction = block_polar(look, ema, split)
            expected = []
            for matrix, state in zip(look, saved, strict=True):
                pieces = []
                for head, old in zip(matrix.split(sizes), state.split(sizes), strict=True):
                    polar = polar5(head).double()
                    local = 0.95 * old.double() + 0.05 * polar.square().mean(-1, keepdim=True)
                    raw = polar / (local.sqrt() + 1e-8)
                    corrected = raw * (polar.norm() / raw.norm().clamp_min(1e-30))
                    pieces.append(corrected)
                expected.append(torch.cat(pieces))
            direct = torch.stack(expected)
            maxima["direction"] = max(maxima["direction"], error(direction.double(), direct))
            for active, target in zip(direction.double().split(sizes, 1), direct.split(sizes, 1), strict=True):
                rel = ((active.norm(dim=(1, 2)) - target.norm(dim=(1, 2))).abs()
                       / target.norm(dim=(1, 2)).clamp_min(1e-20))
                maxima["polar_norm_relative"] = max(maxima["polar_norm_relative"], float(rel.max()))
            mask = ((previous > 0) & (direction > 0)) | ((previous < 0) & (direction < 0))
            assert torch.equal(cautious_source(previous, direction), previous * mask)
            wanted = previous.double() - 0.02 * direct - 0.02 * 0.03 * previous.double() * mask
            muon.step()
            states = torch.stack([muon.state[p]["row_ema"] for p in ps])
            maxima["ema"] = max(maxima["ema"], error(ema, states))
            maxima["weight"] = max(maxima["weight"], error(torch.stack(ps).double(), wanted))
            total += mask.numel()
            aligned += int(mask.sum())
            if index == 1:
                checkpoint = copy.deepcopy(muon.state_dict())
                ps = [torch.nn.Parameter(p.clone()) for p in ps]
                muon = Muon([dict(group, params=ps)])
                muon.load_state_dict(checkpoint)
        # Changing a single query/key cannot rotate any other key or V.
        altered = look.clone()
        altered[:, :64].normal_()
        other = block_polar(altered, saved.clone(), split)
        assert not torch.equal(other[:, :64], direction[:, :64])
        assert torch.equal(other[:, 64:], direction[:, 64:])
        assert 0 < aligned < total and max(maxima.values()) <= 1e-6, maxima
        report[name] = dict(pieces=sizes, maximum=maxima, mask_coordinates=total, decayed=aligned,
                            unaligned=total-aligned, cross_head_error=0.0, checkpoint=True)
    return report


def literal_balance(update):
    """Literal double-precision iteration. Keep a single visibility mask."""
    u = update.double().clone()
    magnitude = u.square().sum(1).sqrt()
    active = magnitude > (1e-3 * magnitude.mean())
    u[~active] = 0.0
    for i in range(1, 12):
        axis = 1 if i % 2 else 0
        u /= u.square().sum(axis, True).sqrt() + 1e-20
    return math.sqrt(u.shape[1]) * u, active


@torch.no_grad()
def algorithm_one():
    torch.manual_seed(727)
    # A balanced sign matrix gives an exact independent RMS target.
    signs = torch.sign(torch.randn(256, 64))
    scales = torch.linspace(0.5, 1.5, 256)[:, None] * torch.linspace(0.5, 1.5, 64)
    g = signs * scales
    g[0] = 0
    g[1] *= 1e-6
    u = balance_direction(g)
    ref, active = literal_balance(g)
    assert not u[:2].count_nonzero() and active.sum() == 254
    row_error = float((u[active].double().square().mean(-1).sqrt() - 1).abs().amax())
    col_error = float((u[active].double().square().mean(0).sqrt() - 1).abs().amax())
    assert max(row_error, col_error, error(u.double(), ref)) <= 1e-6
    closed = balance_direction(torch.tensor([[1.0], [1999.0]]))
    assert closed[0].item() == 0.0 and closed[1].item() == 1.0
    assert not balance_direction(torch.zeros_like(g)).count_nonzero()
    for bad in (0, 2, 12, -1):
        try:
            balance_direction(g, steps=bad)
        except ValueError:
            continue
        raise AssertionError("invalid number of balancing rounds")
    p = torch.nn.Parameter(torch.randn(257, 64) * 0.02)
    make = lambda q: BalancedNesterov([dict(params=[q], lr=ADAM_PEAK)])
    opt = make(p)
    moment = torch.zeros_like(p, dtype=torch.float64)
    peak = state_error = 0.0
    for step in range(5):
        old = p.detach().clone()
        p.grad = torch.randn_like(p)
        p.grad[:5].zero_()
        p.grad[5] *= 1e-6
        moment = 0.95 * moment + 0.05 * p.grad.double()
        direction, keep = literal_balance(0.95 * moment + 0.05 * p.grad.double())
        expected = old.double() - (SINK_GAMMA * ADAM_PEAK) * direction
        opt.step()
        assert torch.equal(old[~keep], p[~keep])
        assert set(opt.state[p]) == {"step", "momentum_buffer"}
        peak = max(peak, error(p.double(), expected))
        state_error = max(state_error, error(opt.state[p]["momentum_buffer"].double(), moment))
        if step == 2:
            snapshot = copy.deepcopy(opt.state_dict())
            p = torch.nn.Parameter(p.clone())
            opt = make(p)
            opt.load_state_dict(snapshot)
    assert max(peak, state_error) < 1e-6
    assert opt.state[p]["step"] == 5
    # The exact same gradient, with only the LR multiplier changed.
    a, b = [torch.nn.Parameter(torch.zeros_like(g)) for _ in range(2)]
    a.grad = b.grad = g
    twinned = BalancedNesterov([dict(params=[a], lr=ADAM_PEAK), dict(params=[b], lr=5*ADAM_PEAK)])
    twinned.step()
    multiple = rms(b) / rms(a)
    assert abs(multiple - 5) <= 1e-6 and error(b, 5*a) < 1e-8
    assert SINK_GAMMA == 0.98
    return dict(gamma=SINK_GAMMA, beta=0.95, K=11, eps=1e-20, tau=1e-3, decay=0.0, masked_rows=2,
                boundary_inclusive=True, zero_matrix=True, row_rms_error=row_error,
                column_rms_error=col_error, oracle_error=error(u.double(), ref),
                multistep_max=peak, momentum_max=state_error, resumed=True,
                identical_gradient_engram_ratio=multiple)


def split_gradients(m, x, y):
    """Detach only the lookup leaf for one replay, preserving all forward values."""
    leaf = m.emb.weight.detach().clone().requires_grad_()
    def untie(module, args, output):
        return F.embedding(args[0], leaf)

    handle = m.emb.register_forward_hook(untie)
    try:
        torch.manual_seed(8401)
        split_loss, _ = m(x, y)
        lookup, head = torch.autograd.grad(split_loss, (leaf, m.emb.weight))
    finally:
        handle.remove()
    torch.manual_seed(8401)
    loss, _ = m(x, y)
    assert torch.equal(loss, split_loss)
    loss.backward()
    tied = m.emb.weight.grad
    assert not head[-1].count_nonzero()
    drift = error(lookup + head, tied)
    assert drift < 1e-6
    grad_norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    factor = min(1.0, 1.0 / (float(grad_norm) + 1e-6))
    return dict(vocab_emb=lookup * factor, lm_head=head[:-1] * factor, tied_vocab=tied,
                bigram=m.memory.tables[0].weight.grad, trigram=m.memory.tables[1].weight.grad), dict(
                    recombined_max=drift, preclip_norm=float(grad_norm), clip=factor,
                    loss=float(loss.detach()), input_only_bos=True, one_physical_update=True)


@torch.no_grad()
def experts():
    """Compare two production stacks at a time against 24 independent 2D loops."""
    torch.manual_seed(8309)
    rows = []
    m = seeded_model("E1")
    opt = optimizer(m, DEVICE)
    for project in ("up", "down"):
        param = getattr(m.layers[2].experts, project)
        group, = (g for g in opt.muon.param_groups if any(p is param for p in g["params"]))
        assert len(group["params"]) == 8 and group["normuon"] and group["cwd"] and not group["split"]
        ps = [torch.nn.Parameter(p.detach().clone()) for p in group["params"][:2]]
        muon = Muon([dict(group, params=ps)])
        lr = group["lr"]
        moments = torch.zeros_like(torch.stack(ps))
        states = torch.zeros((*moments.shape[:-1], 1))
        maxima = dict(weight=0., polar_norm_relative=0., row_ema=0., momentum=0.)
        aligned = changed = 0
        for index in range(3):
            previous = torch.stack(ps)
            gradients = torch.randn_like(previous)
            gradients[:, 0] *= 100
            gradients[:, 1] *= 0.0001
            gradients[0, 7].zero_()
            if index:
                gradients[1, 4].zero_()
            expected = previous.clone()
            for layer in range(len(ps)):
                ps[layer].grad = gradients[layer]
                for expert in range(12):
                    # Only this single matrix and its own state are visible.
                    g = gradients[layer, expert]
                    mom = moments[layer, expert]
                    mom.lerp_(g, 1.0 - 0.95)
                    direction = polar5(g.lerp(mom, 0.95)).double()
                    ema = states[layer, expert]
                    ema.copy_(0.95 * ema.double() + 0.05 * direction.square().mean(1, True))
                    raw = direction / (ema.double().sqrt() + 1e-8)
                    update = raw * (direction.norm() / raw.norm().clamp_min(1e-30))
                    old = previous[layer, expert].double()
                    aligned_mask = ((old > 0) & (update > 0)) | ((old < 0) & (update < 0))
                    aligned += int(aligned_mask.sum())
                    changed += old.numel()
                    expected[layer, expert] = old - lr * update - (lr * 0.03) * (old * aligned_mask)
            muon.step()
            weights = torch.stack(ps)
            actual_ema = torch.stack([muon.state[p]["row_ema"] for p in ps])
            actual_mom = torch.stack([muon.state[p]["momentum_buffer"] for p in ps])
            assert actual_ema.dtype == torch.float32 and actual_ema.shape == states.shape
            assert torch.equal(weights[0, 7], previous[0, 7])
            assert not actual_ema[0, 7].count_nonzero() and not actual_mom[0, 7].count_nonzero()
            maxima["row_ema"] = max(maxima["row_ema"], error(actual_ema, states))
            maxima["momentum"] = max(maxima["momentum"], error(actual_mom, moments))
            maxima["weight"] = max(maxima["weight"], error(weights, expected))
            # Independently measure norm preservation on each physical matrix.
            from v11_optim import normalize_rows
            batch = gradients.flatten(0, 1)
            polar = polar5(batch)
            normalized = normalize_rows(polar, states.flatten(0, 1).clone())
            norm = polar.double().norm(dim=(-1, -2))
            relative = (normalized.double().norm(dim=(-1, -2)) - norm).abs() / norm.clamp_min(1e-30)
            maxima["polar_norm_relative"] = max(maxima["polar_norm_relative"], float(relative.max()))
        assert 0 < aligned < changed and max(maxima.values()) <= 1e-6, maxima
        rows.append(dict(projection=project, shape=list(param.shape), stacks=2, matrices=24, steps=3,
                         row_state=list(actual_ema.shape[1:]), dtype=str(actual_ema.dtype),
                         maximum=maxima, decayed=aligned, not_decayed=changed-aligned, zero_expert=True))
    return dict(cases=rows, maximum=max(max(r["maximum"].values()) for r in rows))


def tied():
    m = seeded_model("E1").train()
    x, y = sample(1, 157)
    g, stats = split_gradients(m, x, y)
    assert all(value.norm() > 0 for value in g.values())
    opt = optimizer(m, DEVICE)
    assert [group["mult"] for group in opt.sinkhorn.param_groups] == [1, 5]
    stats["gradient_norms"] = {name: float(value.norm()) for name, value in g.items()}
    return stats
