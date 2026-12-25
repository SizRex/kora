"""Training-only, bounded-scratch CopyDoc, DualCopyDoc and tied LinearCopyCE.

All quadratic work is striped along the query dimension. PyTorch supplies
BF16 GEMMs; HIP kernels evaluate the FP32 row statistics and their VJPs.
"""

from __future__ import annotations

import math

import torch

from rocm_kernels_pass3 import check, launch

COPY_TILE = 512
CE_TILE = 3072


def addresses(a, b, x, dual):
    check(
        x.shape == a.shape == b.shape
        and x.ndim == 2
        and 0 < x.numel() <= 12288
        and all(t.dtype == torch.long and t.device == x.device for t in (a, b, x)),
        "N2 layout",
    )
    shape = (*x.shape, 4) if dual else x.shape
    p, q = (x.new_empty(shape) for _ in range(2))
    launch(
        "engram",
        (x.numel() + 255) // 256,
        p,
        q,
        a.contiguous(),
        b.contiguous(),
        x.contiguous(),
        x.numel(),
        int(dual),
    )
    return p, q


def static_memory(self, a, b, x, draw=None):
    if not self.training or not x.is_cuda:
        return type(self).forward(self, a, b, x, draw)
    check(self.c.bi == self.c.tri == 65536, "unsupported table size")
    dual = self.tables[0].weight.size(1) == 16
    p, q = addresses(a, b, x, dual)
    m = torch.cat((self.tables[0](p).reshape(*x.shape, 64), self.tables[1](q).reshape(*x.shape, 64)), -1)
    if self.c.dropout:
        draw = torch.rand(len(x), 1, 1, device=x.device) if draw is None else draw
        m = m * (draw >= getattr(self, "drop_buf", self.c.dropout))
    return m


def stripes(t, tile, backward):
    """Include a whole 16-row GEMM halo where possible for efficient MFMA/WMMA."""
    tile = min(tile, max(1, t // 2))
    for lo in range(0, t, tile):
        hi = min(t, lo + tile)
        start = max(0, lo - 16)
        end = min(t, hi + (16 if backward else 0))
        work = min(t, hi + int(backward)) - lo
        yield lo, hi, start, end, work


class _Copy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, meta, params, controls, tile):
        b, h, t, d = q.shape
        check(
            h in (1, 2)
            and d * h == 64
            and 0 < b <= 12
            and 0 < t <= 1024
            and q.shape == k.shape == v.shape
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and params.shape == (h, 4)
            and controls.shape == (b, h, t, 2)
            and params.dtype == controls.dtype == torch.float32
            and meta.dtype == torch.int32
            and meta.shape == (b, t, 5)
            and 1 <= tile <= 512
            and all(z.device == q.device and z.is_contiguous() for z in (q, k, v, meta, params, controls)),
            "invalid CopyDoc operands",
        )
        q, k, v = (z.view(b * h, t, d) for z in (q, k, v))
        out = torch.empty_like(q)
        stats = params.new_empty((b, h, t, 8))
        with torch.autocast("cuda", enabled=False):
            for lo, hi, start, end, _ in stripes(t, tile, False):
                raw = torch.bmm(q[:, start:end], k.mT)
                a = v.new_empty((b * h, hi - lo, t))
                launch(
                    "copy_forward",
                    (hi - lo, b * h, 1),
                    a,
                    stats,
                    raw,
                    meta,
                    params,
                    controls,
                    t,
                    h,
                    lo,
                    start,
                    end - start,
                )
                torch.bmm(a, v, out=out[:, lo:hi])
                del a, raw
        ctx.save_for_backward(q, k, v, meta, params, controls, stats)
        ctx.tile = tile
        return out.view(b, h, t, d), stats[..., 2], stats[..., 3].log(), stats[..., 6], stats[..., 7]

    @staticmethod
    def backward(ctx, dc, dp, ds, dl, dm):
        q, k, v, meta, params, controls, stats = ctx.saved_tensors
        b, h, t, _ = stats.shape
        d = q.size(-1)
        upstream = torch.stack((dp, ds, dl, dm), -1)
        dc = dc.reshape(b * h, t, d).contiguous()
        dq = torch.empty_like(q)
        dctrl = torch.empty_like(controls)
        parts = params.new_empty((b, h, t, 4))
        credit = params.new_empty((b, h, t))
        dk = dv = None
        with torch.autocast("cuda", enabled=False):
            for lo, hi, start, end, work in stripes(t, ctx.tile, True):
                n = hi - lo
                raw = torch.bmm(q[:, start:end], k.mT)
                ga = torch.bmm(dc[:, lo : lo + work], v.mT)
                pair = params.new_empty((b * h, work, t, 2))
                a = q.new_empty((b * h, n, t))
                launch(
                    "copy_adjoint",
                    (work, b * h, 1),
                    a,
                    pair,
                    credit,
                    raw,
                    ga,
                    meta,
                    params,
                    controls,
                    stats,
                    upstream,
                    t,
                    h,
                    lo,
                    start,
                    end - start,
                    n,
                )
                del ga
                g = torch.empty_like(a)
                launch(
                    "copy_combine",
                    (n, b * h, 1),
                    g,
                    parts,
                    dctrl,
                    pair,
                    raw,
                    meta,
                    params,
                    t,
                    h,
                    lo,
                    start,
                    end - start,
                    work,
                )
                del raw, pair
                torch.bmm(g, k, out=dq[:, lo:hi])
                # Fixed order, no scatter writes when multiple queries hit the same source.
                gk = torch.bmm(g.mT, q[:, lo:hi])
                gv = torch.bmm(a.mT, dc[:, lo:hi])
                dk = gk.float() if dk is None else dk.add_(gk)
                dv = gv.float() if dv is None else dv.add_(gv)
                del gk, gv, a, g
        parts[..., 3].copy_(credit)
        return (
            dq.view(b, h, t, d),
            dk.bfloat16().view(b, h, t, d),
            dv.bfloat16().view(b, h, t, d),
            None,
            parts.sum((0, 2)),
            dctrl,
            None,
        )


def pointer(module, h, x, a, prev, rel, y, draw=None, *, tile=COPY_TILE):
    """Same gate controls, masking, dropout and one-step key shift as v25_arms."""
    batch, t = x.shape
    heads = module.heads
    if heads == 2:
        q = module._rms_head(module.q(h).float().unflatten(-1, (2, 32)), module.qn_w)
        key = module._rms_head(module.k(h).float().unflatten(-1, (2, 32)), module.kn_w)
        v = module.v(h).unflatten(-1, (2, 32))
        base, r0, r1, s0 = module.head_ctrl(h).float().unbind(-1)
        rec = torch.stack((2.0 * r0.tanh(), 2.0 * r1.tanh()), 1)
        self_bias = torch.stack((2.0 * s0.tanh(), (2.0 * module.self_bias_1.tanh()).expand_as(s0)), 1)
        ctrl = torch.stack((rec, self_bias), -1)
        scale = module.log_scale.clamp(math.log(0.125), math.log(4.0)).exp() / math.sqrt(32.0)
        credit = torch.stack([w.credit for w in module.witness])
    else:
        q = module.qn(module.q(h).float()).unsqueeze(-2)
        key = module.kn(module.k(h).float()).unsqueeze(-2)
        v = module.v(h).unsqueeze(-2)
        ctrl = h.new_zeros((batch, 1, t, 2), dtype=torch.float32)
        scale = module.scale() / 8.0
        credit = module.witness.credit
    k = torch.cat((torch.zeros_like(key[:, :1]), key[:, :-1]), 1)
    par = torch.stack([z.reshape(heads) for z in (scale, module.beta1, module.beta2, credit)], -1)
    meta = torch.stack((x, prev, a, rel, y), -1).int()
    operands = [z.transpose(1, 2).to(torch.bfloat16).contiguous() for z in (q, k, v)]
    ctx, peak, sharp, lift, mass = _Copy.apply(*operands, meta, par, ctrl, tile)
    ctx = ctx.transpose(1, 2).reshape(batch, t, 64).to(h.dtype)
    details = {}
    if heads == 2:
        u = module.u_cmp
        mix = (
            base
            + u[0] * (peak[:, 0] - peak[:, 1])
            + u[1] * (sharp[:, 0] - sharp[:, 1])
            + u[2] * (lift[:, 0] - lift[:, 1])
        )
        p = mix.sigmoid()
        r = 1.0 - p
        high = p * peak[:, 0] + r * peak[:, 1]
        mass = p * mass[:, 0] + r * mass[:, 1]
        gate = module.gate(torch.cat((h, ctx, high.unsqueeze(-1)), -1)).float().squeeze(-1)
        gate = (
            gate
            + p * (module.witness[0].trust * lift[:, 0])
            + r * (module.witness[1].trust * lift[:, 1])
            + module.w_sharp[0] * sharp[:, 0]
            + module.w_sharp[1] * sharp[:, 1]
        )
        details.update(lift=(p * lift[:, 0] + r * lift[:, 1]).detach(), pi0=p.detach())
    else:
        gate = module.gate(torch.cat((h, ctx, peak[:, 0].unsqueeze(-1)), -1)).float().squeeze(-1)
        gate = gate + module.witness.trust * lift[:, 0]
        mass = mass[:, 0]
        details["lift"] = lift[:, 0].detach()
    present = rel > 0
    if module.training and module.dropout:
        draw = torch.rand(gate.shape, device=x.device) if draw is None else draw
        present = present & (draw >= getattr(module, "drop_buf", module.dropout))
    return dict(
        target_mass_tensor=mass,
        target_mass=mass.detach(),
        src=x,
        gate_logit=gate,
        pre_gate=gate,
        enabled=present,
        guard_weight=module.confidence,
        lam=torch.where(present, gate.sigmoid(), 0.0),
        **details,
    )


class _LinearCE(torch.autograd.Function):
    """First-order training VJP, evaluated in-place while the stripe is hot."""

    @staticmethod
    def forward(ctx, hidden, weight, y, pre, mass, enabled, guard, anchor, z, chunk):
        check(
            weight.shape == (16384, 512)
            and hidden.shape == (*y.shape, 512)
            and hidden.dtype == weight.dtype == torch.float32
            and y.dtype == torch.long
            and pre.shape == mass.shape == enabled.shape == y.shape
            and enabled.dtype == torch.bool
            and pre.dtype == mass.dtype == guard.dtype == anchor.dtype == torch.float32
            and guard.numel() == anchor.numel() == 1
            and 0 < y.numel() <= 12288
            and 1 <= chunk <= 4096
            and all(v.device == hidden.device for v in (weight, y, pre, mass, enabled, guard, anchor)),
            "invalid tied CE operands",
        )
        n = y.numel()
        shape = y.shape
        y, pre, mass, enabled = (x.contiguous().view(-1) for x in (y, pre, mass, enabled))
        inv = (y >= 0).sum().clamp_min(1).float().reciprocal()
        stats, src, gate = (hidden.new_empty((n, width)) for width in (4, 4, 2))
        chunk = min(chunk, max(1, n // 2))
        with torch.autocast("cuda", enabled=False):
            x, w = hidden.reshape(-1, 512).bfloat16(), weight.bfloat16()
            dh, dw = torch.empty_like(x), None
            scratch = w.new_empty((chunk, 16384))
            for lo in reversed(range(0, n, chunk)):
                hi = min(lo + chunk, n)
                g = scratch[: hi - lo]
                torch.mm(x[lo:hi], w.T, out=g)
                launch(
                    "copy_ce",
                    hi - lo,
                    g,
                    stats[lo:hi],
                    src[lo:hi],
                    gate[lo:hi],
                    y[lo:hi],
                    pre[lo:hi],
                    mass[lo:hi],
                    enabled[lo:hi],
                    guard,
                    anchor,
                    inv,
                    float(z),
                )
                torch.mm(g, w, out=dh[lo:hi])
                part = g.T @ x[lo:hi]
                dw = part.float() if dw is None else dw.add_(part)
                del part, g
        ctx.save_for_backward(
            dh.view_as(hidden).float(),
            dw,
            src[:, 0].view(shape),
            src[:, 1].view(shape),
            src[:, 2].sum().view_as(guard),
        )
        main = (stats[:, 0] + stats[:, 2]).sum() / (y >= 0).sum().clamp_min(1)
        base = stats[:, 1].sum() / (y >= 0).sum().clamp_min(1)
        info = torch.stack((main, base))
        logp = stats[:, 3].view(shape)
        gate = gate.view(*shape, 2)
        ctx.mark_non_differentiable(info, logp, gate)
        return main + anchor * base, info, logp, gate

    @staticmethod
    def backward(ctx, grad, *_):
        dh, dw, dp, dm, dg = ctx.saved_tensors
        return dh * grad, dw * grad, None, dp * grad, dm * grad, None, dg * grad, None, None, None


def linear_ce(hidden, weight, labels, ptr, anchor, z, chunk=CE_TILE):
    result, info, peak, gates = _LinearCE.apply(
        hidden,
        weight,
        labels,
        ptr["pre_gate"],
        ptr["target_mass_tensor"],
        ptr["enabled"],
        ptr["guard_weight"],
        anchor,
        z,
        chunk,
    )
    ptr.update(log_p_max=peak.clamp(-12.0, 0.0), gate_logit=gates[..., 0], lam=gates[..., 1])
    return result, info
