"""Training-only residual/Canon and expert epilogues for the 512-wide E4 trunk."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import rocm_fast as p2
from rocm_kernels_pass3 import check, launch


class SquaredExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, up, down, slot, order, tiles, ranges):
        w0, w1 = p2._shadow("up", up), p2._shadow("down", down)
        packed = w0.new_empty((len(order), 512))
        p2._launch("moe_pack8", len(order) // 4, packed, x, order, tiles)
        act, pre = (w0.new_empty((len(order), 576)) for _ in range(2))
        y = torch.empty_like(packed)
        launch("up_squared", (len(tiles), 9, 1), act, pre, packed, w0, tiles)
        launch("down_squared", (len(tiles), 8, 1), y, act, w1, tiles)
        ctx.save_for_backward(packed, w0, w1, pre, tiles, ranges, slot)
        return y

    # The saved rounded preactivation has the exact P2 layout, so ddown,
    # wdown, dup and wup can continue to use their qualified fast adjoints.
    backward = staticmethod(p2._Grouped.backward)


class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        check(
            x.dtype == torch.bfloat16
            and x.numel() % 8 == 0
            and x.data_ptr() % 16 == 0
            and x.is_contiguous()
            and x.numel() <= 12288 * 2304,
            "ReLU square ABI",
        )
        n = x.numel() // 8
        y = torch.empty_like(x)
        launch("relu_square", (n + 255) // 256, y, x, x, n, 0)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        g = dy.contiguous()
        if g.data_ptr() % 16:
            g = g.clone()
        n = x.numel() // 8
        dx = torch.empty_like(x)
        launch("relu_square", (n + 255) // 256, dx, x, g, n, 1)
        return dx


class Entry(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, w16, prev, delta, change, before, gain, taps, rel, strip, paired):
        ctx.paired = paired
        n = rel.numel()
        write = int(prev is not None)
        check(
            x.shape == (*rel.shape, 2, 512)
            and 0 < n <= 12288
            and x.dtype == torch.float32
            and weight.shape == w16.shape == (4, 1024)
            and w16.dtype == torch.bfloat16
            and taps.shape == (4, 512)
            and gain.shape == (512,)
            and rel.dtype == torch.long
            and weight.dtype == gain.dtype == taps.dtype == torch.float32
            and 4 <= strip <= 64
            and all(t.is_contiguous() and t.device == x.device for t in (x, w16, rel, taps, gain)),
            "HC ABI",
        )
        if write:
            check(
                prev.shape == (4, n)
                and prev.dtype == torch.float32
                and delta.shape == (*rel.shape, 512)
                and delta.dtype == torch.bfloat16
                and change is None
                and before is None,
                "write layout",
            )
        else:
            check(
                change.shape == before.shape == (*rel.shape, 512)
                and change.dtype == before.dtype == torch.float32
                and delta is None,
                "correction layout",
            )
        out = x.new_empty((*rel.shape, 512))
        ctrl, inv = x.new_empty((4, n)), x.new_empty((2, n))
        mid = torch.empty_like(x)
        grid = (n + strip - 1) // strip
        launch(
            "hc_canon",
            grid,
            out,
            ctrl,
            inv,
            mid,
            x,
            w16,
            prev if write else x,
            delta if write else w16,
            x if write else change,
            gain,
            taps,
            rel,
            n,
            strip,
            write,
        )
        ctx.save_for_backward(x if write else mid, weight, w16, ctrl, inv, prev, delta, gain, taps, rel)
        ctx.strip, ctx.write = strip, write
        return out, ctrl, mid

    @staticmethod
    def backward(ctx, grad, dc, hand):
        x, w, w16, ctrl, inv, prev, delta, gain, taps, rel = ctx.saved_tensors
        n, strip, write = rel.numel(), ctx.strip, ctx.write
        grid = (n + strip - 1) // strip
        dx, dw = torch.empty_like(x), torch.empty_like(w)
        proj = x.new_empty((grid, 4096))
        parts = x.new_empty((grid, 5, 512))
        dp = torch.empty_like(prev) if write else None
        dd = torch.empty_like(delta) if write else None
        dh, db = (None, None) if write else (x.new_empty(grad.shape), x.new_empty(grad.shape))
        launch(
            "hc_canon_grad",
            grid,
            dx,
            proj,
            parts,
            dp if write else dx,
            dd if write else dx,
            dx if write else dh,
            dx if write else db,
            grad.contiguous(),
            dc.contiguous(),
            hand.contiguous(),
            x,
            w16,
            ctrl,
            inv,
            prev if write else x,
            delta if write else w16,
            gain,
            taps,
            rel,
            n,
            strip,
            write,
        )
        if ctx.paired:
            check(grid % 2 == 0 and n % strip == 0, "split HC reductions must be aligned")
            a, b = proj.chunk(2)
            tail = torch.empty_like(dw)
            p2._launch("hc_finish", 128, dw, a, len(a))
            p2._launch("hc_finish", 128, tail, b, len(b))
            dw.add_(tail)
            p, q = parts.chunk(2)
            partial = p.sum(0) + q.sum(0)
        else:
            p2._launch("hc_finish", 128, dw, proj, grid)
            partial = parts.sum(0)
        return dx, dw, None, dp, dd, dh, db, partial[0], partial[1:], None, None, None


def entry(layer, k, x, rel, prev=None, delta=None, change=None, before=None, paired=False):
    hc = layer.hc[k]
    norm = layer.post if k else layer.pre
    gain = F.pad(norm.weight, (0, norm.folded), value=1.0) if hasattr(norm, "folded") else norm.weight
    weight = hc.proj.weight
    return Entry.apply(
        x,
        weight,
        p2._shadow(hc, weight),
        prev,
        delta,
        change,
        before,
        gain,
        layer.canon[k].weight,
        rel,
        layer._hc_strip,
        paired,
    )


def bridge_body(layer, x, rope, allowed, i, value0, route, rel, change, before):
    z, c1, carry = entry(layer, 0, x, rel, change=change, before=before)
    if getattr(allowed, "bounds", None) is not None and layer._gated_qkv:
        from attention_pass3 import Attention

        q, k, v, gate = prepare_qkv(layer, z, rope, value0, route)
        if i == 0:
            value0 = v.view(*z.shape[:2], 4, 64).transpose(1, 2)
        a = Attention.apply(q, k, v, allowed.bounds, gate).view(*z.shape[:2], 8, 64)
    else:
        a, value0 = layer.attention(z, rope, allowed, None, i, value0, route)
        a = a * layer._gate_sigmoid(layer, layer.output_gate(z)).unsqueeze(-1)
    d = layer.out(a.flatten(2)).contiguous()
    z, c2, mid = entry(layer, 1, carry, rel, c1, d)
    pre = layer.up(z)
    y = Square.apply(pre) if pre.numel() % 8 == 0 else F.relu(pre).square()
    out, read, info = p2._exit_stage(layer, z, layer.down(y), mid, c2, boundary=True)
    return out, value0, info, read


class Router(torch.autograd.Function):
    """Preserve FP32 decisions. Split only the long 12 x tokens x 512 dW."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        g = grad.contiguous()
        dx = g @ w
        if len(x) % 128:
            return dx, g.T @ x
        parts = torch.bmm(g.view(-1, 128, 12).mT, x.view(-1, 128, 512))
        return dx, parts.sum(0)


def router(original, model):
    def selection(x, w, bias, *, reference=False):
        if not (
            model.training
            and x.is_cuda
            and not reference
            and w.shape == (12, 512)
            and x.dtype == w.dtype == torch.float32
            and x.is_contiguous()
        ):
            return original(x, w, bias, reference=reference)
        with torch.autocast("cuda", enabled=False):
            logits = Router.apply(x, w)
            n = len(x)
            check(
                bias.shape == (12,)
                and bias.dtype == torch.float32
                and bias.is_contiguous()
                and bias.data_ptr() % 16 == 0
                and logits.data_ptr() % 16 == 0
                and 0 < n <= 12288,
                "router layout",
            )
            ids = x.new_empty((n, 2), dtype=torch.long)
            margin = x.new_empty(n)
            launch("router_choices", (n + 255) // 256, ids, margin, logits, bias, n)
            prob = logits.gather(-1, ids).softmax(-1)
            return ids, prob, margin

    return selection


class GateProjection(torch.autograd.Function):
    """Reuse the BF16 activation of the joined QKV projection for the eight
    output gates. Preserve the separate Q and KV adjoints in FP32.
    """

    @staticmethod
    def forward(ctx, z, wq, wkv, wg, joined, gate16, chunk):
        x = z.reshape(-1, 512).bfloat16()
        ctx.save_for_backward(x, joined, gate16)
        ctx.shape, ctx.chunk = z.shape, chunk
        return x @ joined.T, x @ gate16.T

    @staticmethod
    def backward(ctx, grad, dg):
        x, joined, gate = ctx.saved_tensors
        gq, gkv = grad.chunk(2, dim=1)
        wq, wkv = joined.chunk(2)
        dz = (gq @ wq).float().add_(gkv @ wkv).add_(dg @ gate)
        if ctx.chunk and len(x) > ctx.chunk and len(x) % ctx.chunk == 0:
            shards = len(x) // ctx.chunk
            dw = torch.bmm(grad.view(shards, -1, 1024).mT, x.view(shards, -1, 512)).sum(
                0, dtype=torch.float32
            )
        else:
            dw = (grad.T @ x).float()
        dq, dkv = dw.chunk(2)
        return dz.view(ctx.shape), dq, dkv, (dg.T @ x).float(), None, None, None


def prepare_qkv(layer, z, rope, initial, route):
    wq, wkv, wg = layer.q.weight, layer.kv.weight, layer.output_gate.weight
    cache = p2._update_casts.get()
    key = (layer, id(wq), wq._version, id(wkv), wkv._version, z.device)
    joined = cache.get(key) if cache is not None else None
    if joined is None:
        with torch.no_grad():
            joined = torch.cat((wq, wkv)).bfloat16()
        if cache is not None:
            cache[key] = joined
    raw, logits = GateProjection.apply(
        z, wq, wkv, wg, joined, p2._shadow(layer.output_gate, wg), layer._qkv_grad_rows
    )
    initial = initial.transpose(1, 2).reshape(-1, 4, 64).contiguous() if route is not None else None
    controls = route.value_logits if route is not None else None
    q, k, v = p2._QKVPost.apply(
        raw, layer.qn.weight, layer.kn.weight, *rope, initial, controls, 16 if layer.partial else 32
    )
    return q, k, v, logits.sigmoid()


class Depth(torch.autograd.Function):
    """Thread the depth-bank adjoint through normal autograd edges.

    An identity return exposes the same anchors to the next layer without
    overwriting their contents. An unconsumed final bank costs no zero fill.
    """

    @staticmethod
    def forward(ctx, x, bank, query, identity, paired):
        b, t, k, d = bank.shape
        n = b * t
        check(
            x.shape == (b, t, 512)
            and d == 512
            and 1 <= k <= 4
            and query.shape == (512,)
            and identity.ndim == 0
            and 0 < n <= 12288
            and all(
                a.is_contiguous() and a.dtype == torch.float32 and a.device == x.device
                for a in (x, bank, query, identity)
            ),
            "depth layout",
        )
        y = torch.empty_like(x)
        prob = x.new_empty((b, t, k + 1))
        rms = x.new_empty((b, t))
        p2._launch(f"route{k}", n, y, prob, rms, x, bank, query, identity)
        ctx.save_for_backward(x, bank, query, prob, rms)
        ctx.mark_non_differentiable(prob)
        ctx.set_materialize_grads(False)
        ctx.paired = paired
        return y, prob, bank.view_as(bank)

    @staticmethod
    def backward(ctx, grad, _dp, incoming):
        x, bank, q, p, rms = ctx.saved_tensors
        if grad is None:
            return None, incoming, None, None, None
        n, k = rms.numel(), bank.size(-2)
        blocks = (n + 7) // 8
        dx, db = torch.empty_like(x), torch.empty_like(bank)
        dq, di = x.new_empty((blocks, 512)), x.new_empty(blocks)
        launch(
            "bank_adjoint",
            blocks,
            dx,
            db,
            dq,
            di,
            grad.contiguous(),
            bank if incoming is None else incoming.contiguous(),
            x,
            bank,
            q,
            p,
            rms,
            n,
            k,
            int(incoming is not None),
        )
        if ctx.paired:
            u, v = dq.chunk(2)
            a, b = di.chunk(2)
            return dx, db, u.sum(0) + v.sum(0), a.sum() + b.sum(), None
        return dx, db, dq.sum(0), di.sum(), None
