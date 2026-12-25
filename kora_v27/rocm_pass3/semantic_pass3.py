"""FP32 LatinXOR product keys and a fixed-order split reduction for dKeys."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from rocm_kernels_pass3 import check, launch


class Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, keys):
        ctx.save_for_backward(query, keys)
        return torch.bmm(query, keys.mT)

    @staticmethod
    def backward(ctx, grad):
        q, keys = ctx.saved_tensors
        h, n, d = q.shape
        dq = torch.bmm(grad, keys)
        s = 128 if n % 128 == 0 else n
        a = q.reshape(-1, s, d)
        b = grad.reshape(-1, s, 64)
        partial = torch.bmm(a.mT, b).view(h, -1, d, 64)
        return dq, partial.sum(1).mT


def scores(self, z, bank):
    if not self.training or not z.is_cuda:
        return self._plain_scores(z, bank)
    q = self.query(z).reshape(-1, 4, 2, 32).transpose(0, 1)
    a, b = F.normalize(q, dim=-1, eps=1.0e-8).unbind(2)
    tau = self.log_tau.clamp(math.log(2.0), math.log(32.0)).exp()[:, None, None]
    left = Product.apply(a, F.normalize(bank.k1, dim=-1)) * tau
    right = Product.apply(b, F.normalize(bank.k2, dim=-1)) * tau
    pair = F.normalize(torch.cat((a[..., :8], b[..., :8]), -1), dim=-1)
    d = Product.apply(pair, F.normalize(bank.u, dim=-1))
    return left, right, d - d.mean(-1, keepdim=True), a


class Select(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, term, b1, b2):
        n = left.size(1)
        check(
            left.shape == right.shape == term.shape == (4, n, 64)
            and 0 < n <= 12288
            and b1.shape == b2.shape == (4, 64)
            and all(
                t.dtype == torch.float32 and t.device == left.device and t.is_contiguous()
                for t in (left, right, term, b1, b2)
            ),
            "LatinXOR layout",
        )
        ids = left.new_empty((4, n, 4), dtype=torch.long)
        raw = left.new_empty((4, n, 4))
        launch("semantic_select", ((n + 3) // 4, 4, 1), ids, raw, left, right, term, b1, b2, n)
        ctx.save_for_backward(ids)
        ctx.mark_non_differentiable(ids)
        return ids, raw

    @staticmethod
    def backward(ctx, _, grad):
        (ids,) = ctx.saved_tensors
        n = ids.size(1)
        dl, dr, dt = (grad.new_empty((4, n, 64)) for _ in range(3))
        g = grad.contiguous()
        if g.data_ptr() % 16:
            g = g.clone()
        launch("semantic_grad", n, dl, dr, dt, ids, g, 4 * n)
        return dl, dr, dt, None, None


def selector(original):
    def select(self, left, right, term, replay=None, layer=None):
        if (
            not self.training
            or not left.is_cuda
            or replay is not None
            or self.top != 4
            or self.shortlist != 8
            or self.c.sem_lambda != 0.5
        ):
            return original(self, left, right, term, replay, layer)
        ids, raw = Select.apply(left.contiguous(), right.contiguous(), term.contiguous(), self.b1, self.b2)
        return ids, raw.softmax(-1)

    return select


class WeightedRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, ids, prob, offset):
        n = ids.numel() // 16
        shape = ids.shape
        pos, p = (v.reshape(n, 4, 4).transpose(0, 1).contiguous() for v in (ids, prob))
        check(
            weight.shape == (16384, 64)
            and weight.dtype == p.dtype == torch.float32
            and ids.shape == prob.shape
            and ids.shape[-2:] == (4, 4)
            and ids.dtype == torch.long
            and weight.is_contiguous()
            and 0 < n <= 12288
            and weight.data_ptr() % 8 == p.data_ptr() % 16 == 0,
            "semantic values ABI",
        )
        out = weight.new_empty((*shape[:2], 256))
        launch("sem_read", (4 * n + 7) // 8, out, weight, pos, p, n)
        ctx.save_for_backward(weight, pos, p, ids, offset)
        return out

    @staticmethod
    def backward(ctx, dy):
        weight, pos, p, ids, offset = ctx.saved_tensors
        n = pos.size(1)
        dp = torch.empty_like(p)
        values = dy.new_empty((*ids.shape, 64))
        launch("sem_read_grad", (4 * n + 7) // 8, values, dp, dy.contiguous(), weight, pos, p, n)
        dw = torch.ops.aten.embedding_dense_backward(values, ids + offset, len(weight), -1, False)
        return dw, None, dp.transpose(0, 1).reshape_as(ids), None


def forward(self, h, info, bank, replay=None, layer=None, dynamic=None, ids=None, cache=None):
    if not self.training or not h.is_cuda or cache is not None or dynamic is not None:
        return type(self).forward(self, h, info, bank, replay, layer, dynamic, ids, cache)
    z, idx, prob, _ = self.route(h, bank, replay, layer)
    read = self.read(WeightedRead.apply(bank.values.weight, idx, prob, self.offset))
    gate = self.gate(torch.cat((z, read), -1)).float().sigmoid()
    idx, order = idx.sort(dim=-1)
    info.update(slots=idx, probs=prob.detach().gather(-1, order), gate=gate.detach().squeeze(-1))
    return h + gate * self.out(read)
