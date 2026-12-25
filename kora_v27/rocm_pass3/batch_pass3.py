"""One B12 autograd graph with B6-compatible parameter reductions.

The activation tensor is B12 throughout the trunk. HC, attention, the large
linear projections and the two sorted expert products process it at once.
Gradients of a shared matrix are first reduced in two canonical B6 stripes,
so the BF16-to-FP32 rounding points match the two-microbatch reference.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

import rocm_copy_pass3 as copy
import rocm_fast as p2
import rocm_fast_pass3 as f
import rocm_trunk_pass3 as trunk
from attention_pass3 import Attention, spans
from rocm_kernels_pass3 import check


def alias_bank(bank):
    # Three semantic layers share each bank. Give autograd two edges so that
    # their contributions add within the stripe before the inter-stripe sum.
    w = bank.values.weight.view_as(bank.values.weight)

    def values(x):
        return F.embedding(x, w)

    values.weight = w
    return SimpleNamespace(
        k1=bank.k1.view_as(bank.k1), k2=bank.k2.view_as(bank.k2), u=bank.u.view_as(bank.u), values=values
    )


class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.shape, ctx.dtype = x.shape, x.dtype
        z = x.reshape(-1, x.size(-1)).bfloat16()
        ww = w.bfloat16()
        ctx.save_for_backward(z, ww)
        return (z @ ww.T).view(*x.shape[:-1], ww.size(0))

    @staticmethod
    def backward(ctx, dy):
        z, w = ctx.saved_tensors
        g = dy.reshape(-1, w.size(0))
        dx = (g @ w).to(ctx.dtype).view(ctx.shape)
        parts = [(a.T @ b).float() for a, b in zip(g.chunk(2), z.chunk(2))]
        return dx, parts[0] + parts[1]


def project_qkv(layer, z, rope, initial, route):
    # Q and KV have separate activation-gradient rounding points. The weight
    # adjoint is reduced over three 2048-row tiles for each original stripe.
    parts = []
    for i, cut in enumerate((slice(0, 6), slice(6, 12))):
        parts.append(
            trunk.prepare_qkv(
                layer,
                z[cut],
                tuple(p[cut] for p in rope),
                initial[cut] if initial is not None else None,
                route,
            )
        )
    return tuple(torch.cat(group, dim=0) for group in zip(*parts))


class JointExperts(torch.autograd.Function):
    forward = staticmethod(trunk.SquaredExperts.forward)

    @staticmethod
    def backward(ctx, grad):
        packed, w0, w1, pre, tiles, ranges, slot = ctx.saved_tensors
        g = grad.contiguous()
        da = p2._moe_mm("moe_ddown", g, w1, tiles, pre)

        def weight(name, dy, x):
            # Sorted rows stay in their stripe, with 64-aligned boundaries.
            a, b = ranges.unbind(0)
            return p2._moe_dw(name, dy, x, a).add_(p2._moe_dw(name, dy, x, b))

        dw1 = weight("moe_wdown", g, pre)
        dz = p2._moe_mm("moe_dup", da, w0, tiles)
        dw0 = weight("moe_wup", da, packed)
        n = len(slot) // 2
        dx = packed.new_empty((n, 512), dtype=torch.float32)
        p2._launch("moe_merge", (n + 3) // 4, dx, dz, slot, n)
        return dx, dw0, dw1, None, None, None, None


def expert_exit(layer, z, shared, mid, ctrl):
    import v11_moe as moe

    e = layer.experts
    if e is None:
        out, r, _, _ = p2._HCExit.apply(mid, ctrl, shared.contiguous(), None, None, None, True)
        return out, r, None
    x = z.view(-1, 512)
    ids, prob, margin = (
        torch.cat(v) for v in zip(*[moe.selection(a, e.router.weight, e.bias) for a in x.chunk(2)])
    )
    first, second = [p2._moe_plan(a, len(e.up)) for a in ids.chunk(2)]
    s0, o0, t0, r0, c0, w0 = first
    s1, o1, t1, r1, c1, w1 = second
    offset = len(o0)
    # Inactive order slots are never read by moe_pack8. Only valid entries
    # refer to the unpadded input, hence the separate offsets.
    t1[:, 1].add_(offset)
    r1[:, 0].add_(offset)
    slot = torch.cat((s0, s1 + offset))
    order = torch.cat((o0, o1 + len(s0)))
    tiles = torch.cat((t0, t1))
    ranges = torch.stack((r0, r1))
    values = JointExperts.apply(x, e.up, e.down, slot, order, tiles, ranges)
    out, r, sms, rms = p2._HCExit.apply(mid, ctrl, shared.contiguous(), prob, values, slot, True)
    shape = z.shape[:-1]
    info = dict(
        ids=ids.view(*shape, 2),
        probs=prob.detach().view(*shape, 2),
        margin=margin.view(*shape),
        counts=c0 + c1,
        work=w0 + w1,
        overflow=ids.new_zeros((), dtype=torch.bool),
        shared_ms=sms,
        routed_ms=rms,
    )
    return out, r, info


def block(layer, x, rope, bounds, i, initial, route, rel, h, before):
    z, c1, carry = trunk.entry(layer, 0, x, rel, change=h, before=before, paired=True)
    q, k, v, gate = project_qkv(layer, z, rope, initial, route)
    if i == 0:
        initial = v.view(12, 1024, 4, 64).transpose(1, 2)
    a = Attention.apply(q, k, v, bounds, gate).view(12, 1024, 8, 64)
    d = Linear.apply(a.flatten(2), layer.out.weight)
    z, c2, mid = trunk.entry(layer, 1, carry, rel, c1, d, paired=True)
    pre = Linear.apply(z, layer.up.weight)
    y = trunk.Square.apply(pre)
    shared = Linear.apply(y, layer.down.weight)
    out, read, info = expert_exit(layer, z, shared, mid, c2)
    return out, initial, info, read


def objective(model, ids, labels, draws):
    check(
        ids.shape == labels.shape == (12, 1024)
        and model._entry
        and model._native_gqa
        and model._squared_experts,
        "paired graph requires the complete B12 trunk",
    )
    slices = (slice(0, 6), slice(6, 12))
    offsets = spans(ids)
    rel = (torch.arange(ids.numel(), device=ids.device) - offsets[:, 0]).view_as(ids)
    rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
    a, b = f.core.history_ids(ids, None)
    labels = labels.masked_fill(labels == f.core.BOS, -100)
    if draws is None:
        draws = [
            (torch.rand(6, 1, 1, device=ids.device), torch.rand(6, 1024, device=ids.device)) for _ in slices
        ]
    else:
        draws = [(draws[0][cut], draws[1][cut]) for cut in slices]
    bank_aliases = [alias_bank(model.bank) for _ in slices]
    vocab = [model.emb.weight.view_as(model.emb.weight) for _ in slices]
    raw = torch.cat([F.embedding(ids[cut], w) for cut, w in zip(slices, vocab)])
    mem = [model.memory(a[cut], b[cut], ids[cut], dr[0]) for cut, dr in zip(slices, draws)]
    x = f.frontier.seed_streams(raw, 2).contiguous()
    before = f.frontier.read_streams(x)
    initial = bank = None
    info = dict(semantic={}, depth={}, moe={}, address_replays=0)
    for i, layer in enumerate(model.layers):
        h = before
        if i % model.c.depth_stride == 0:
            anchor = F.rms_norm(h, (512,), eps=1.0e-5).unsqueeze(-2)
            bank = anchor if bank is None else torch.cat((bank, anchor), -2)
        route = None
        if i:
            route = model.depth[str(i)]
            h, info["depth"][str(i)], bank = trunk.Depth.apply(
                h, bank, route.query, route.identity_logit, True
            )
        if i in model.c.static_layers:
            j = model.c.static_layers.index(i)
            h = torch.cat([model.memory.inject(h[cut], m, j) for cut, m in zip(slices, mem)])
        if str(i) in model.semantic:
            details = [{}, {}]
            reader = model.semantic[str(i)]
            h = torch.cat(
                [
                    reader(h[cut], detail, alias, None, str(i), None, ids[cut], None)
                    for cut, detail, alias in zip(slices, details, bank_aliases)
                ]
            )
            info["semantic"][str(i)] = {key: torch.cat([d[key] for d in details]) for key in details[0]}
        x, initial, detail, before = block(
            layer, x, rope, offsets, i, initial, route, rel, h.contiguous(), before
        )
        if detail is not None:
            info["moe"][str(i)] = detail
    anchor = model.anchor_buf if hasattr(model, "anchor_buf") else before.new_tensor(model.anchor)
    counts = (labels >= 0).reshape(2, -1).sum(-1)
    weights = counts.double() / counts.sum().clamp_min(1)
    total = 0.0
    details = []
    for j, cut in enumerate(slices):
        end = f.backout(model, x[cut], bank[cut]) if model.has_backout else before[cut]
        h = model.final(end)
        ptr = copy.pointer(
            model.pointer,
            h,
            ids[cut],
            a[cut],
            b[cut],
            rel[cut],
            labels[cut],
            draws[j][1],
            tile=model._copy_tile,
        )
        loss, parts = copy.linear_ce(
            h, vocab[j][:16384], labels[cut], ptr, anchor, model.c.z_loss, model._ce_tile
        )
        total = total + loss.double() * weights[j]
        details.append((ptr, parts))
    info["loss_parts"] = sum(part * weights[j].float() for j, (_, part) in enumerate(details))
    info["draft_losses"] = before.new_empty(0)
    info["pointer"] = {
        k: torch.cat([v[k] for v, _ in details]) if val.ndim else val for k, val in details[0][0].items()
    }
    return total, info
