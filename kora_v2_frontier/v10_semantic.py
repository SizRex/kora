"""Shared product keys. Selection uses the load bias, the differentiable read excludes it."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from v10_core import Linear, gate_sigmoid, norm, tile_bmm


class SharedSemBank(nn.Module):
    def __init__(self, c, mode):
        super().__init__()
        h, n, d = c.sem_heads, c.sem_side, c.sem_key
        self.k1 = nn.Parameter(torch.randn(h, n, d) / math.sqrt(d))
        self.k2 = nn.Parameter(torch.randn(h, n, d) / math.sqrt(d))
        self.values = nn.Embedding(h * n * n, c.sem_value)
        nn.init.normal_(self.values.weight, std=0.02)
        if mode != "xor":
            raise ValueError("the arena requires LatinXOR")
        self.u = nn.Parameter(torch.randn(h, n, 16) / 4.0)


def marginal_top(left, right, count):
    """Exact top-count for an additive score, bounded by count**2 pairs."""
    side = left.shape[-1]
    k = min(side, count)
    a, i = left.topk(k)
    b, j = right.topk(k)
    values, pairs = (a.unsqueeze(-1) + b.unsqueeze(-2)).flatten(-2).topk(count)
    return values, i.gather(-1, pairs // k), j.gather(-1, pairs % k)


class Semantic(nn.Module):
    decode_tie = 2.0**-15

    def __init__(self, c, mode):
        super().__init__()
        self.c = c
        if mode != "xor":
            raise ValueError("the arena requires LatinXOR")
        h, n, d, v = c.sem_heads, c.sem_side, c.sem_key, c.sem_value
        self.top = min(n * n, 4)
        self.shortlist = min(n * n, 8)
        self.pre = norm(c.d)
        self.query = Linear(c.d, 2 * h * d, bias=False)
        self.log_tau = nn.Parameter(torch.full((h,), math.log(8.0)))
        for name in ("b1", "b2", "ema1", "ema2"):
            self.register_buffer(name, torch.zeros(h, n))
        self.register_buffer("offset", torch.arange(h).view(1, 1, h, 1) * n * n, persistent=False)
        self.read = norm(h * v)
        self.out = Linear(h * v, c.d, bias=False)
        self.gate = Linear(c.d + h * v, 1)
        nn.init.normal_(self.out.weight, std=0.02 / math.sqrt(6 * c.layers))
        nn.init.normal_(self.gate.weight, std=0.01)
        nn.init.constant_(self.gate.bias, -1.0)

    def scores(self, z, bank):
        c = self.c
        q = self.query(z).reshape(-1, c.sem_heads, 2, c.sem_key).transpose(0, 1)
        a, b = F.normalize(q, dim=-1, eps=1e-8).unbind(2)
        tau = self.log_tau.clamp(math.log(2.0), math.log(32.0)).exp()[:, None, None]
        left = tile_bmm(self, a, F.normalize(bank.k1, dim=-1).mT) * tau
        right = tile_bmm(self, b, F.normalize(bank.k2, dim=-1).mT) * tau

        def cos(x, u):
            return tile_bmm(self, F.normalize(x, dim=-1), F.normalize(u, dim=-1).mT)

        d = cos(torch.cat((a[..., :8], b[..., :8]), -1), bank.u)
        return left, right, d - d.mean(-1, keepdim=True), a

    def bonus(self, term, i, j):
        return self.c.sem_lambda * term.gather(-1, i ^ j)

    def tie_order(self, descending, slots, k):
        """Use slot order inside an FP32 near-tie, without rounding read weights."""
        breaks = descending[..., :-1] - descending[..., 1:] > self.decode_tie
        group = F.pad(breaks.long(), (1, 0)).cumsum(-1)
        key = group * (self.c.sem_side**2) + slots
        return key.topk(k, largest=False).indices

    def select(self, left, right, term, replay=None, layer=None):
        n = self.c.sem_side
        with torch.no_grad():
            # CPU fusion changes low bits before topk. Resolve an ambiguous
            # cutoff by address in CPU inference only. Keep the V1 training
            # and GPU evaluation equations, including their shortlist size.
            stable = not self.training and left.device.type == "cpu"
            extra = int(stable or replay is not None)
            count = min(n * n, self.shortlist + extra)
            scores, i, j = marginal_top(left + self.b1[:, None], right + self.b2[:, None], count)
            m = self.shortlist
            if stable:
                chosen = self.tie_order(scores, i * n + j, m)
                i, j = i.gather(-1, chosen), j.gather(-1, chosen)
                shortlist_scores = scores.gather(-1, chosen)
            else:
                i, j = i[..., :m], j[..., :m]
                shortlist_scores = scores[..., :m]
            ranked = shortlist_scores + self.bonus(term, i, j)
            if self.top < m:
                best, order = ranked.topk(min(m, self.top + extra))
                if stable:
                    choice = self.tie_order(best, (i * n + j).gather(-1, order), self.top)
                    order = order.gather(-1, choice)
                else:
                    order = order[..., : self.top]
                i, j = i.gather(-1, order), j.gather(-1, order)
            if replay is not None:
                close = torch.zeros_like(scores[..., :1], dtype=torch.bool)
                if count > m:
                    close = scores[..., m - 1 : m] - scores[..., m : m + 1] <= self.decode_tie
                if self.top < m:
                    k = self.top
                    close = close | (best[..., k - 1 : k] - best[..., k : k + 1] <= self.decode_tie)
                ids = replay.resolve(layer, i * n + j, close)
                i, j = ids // n, ids % n
        raw = left.gather(-1, i) + right.gather(-1, j) + self.bonus(term, i, j)
        return i * n + j, raw.softmax(-1)

    def route(self, h, bank, replay=None, layer=None):
        with torch.autocast(h.device.type, enabled=False):
            z = self.pre(h.float())
            left, right, term, query = self.scores(z, bank)
            ids, prob = self.select(left, right, term, replay, layer)
            shape = (*h.shape[:2], self.c.sem_heads, self.top)
            return z, ids.transpose(0, 1).reshape(shape), prob.transpose(0, 1).reshape(shape), query

    def forward(self, h, info, bank, replay=None, layer=None, dynamic=None, ids=None, cache=None):
        z, idx, prob, query = self.route(h, bank, replay, layer)
        v = bank.values(idx + self.offset)
        read = self.read((v * prob[..., None]).sum(-2).flatten(-2))
        if dynamic is not None:
            read = read + dynamic(z, query, ids, cache)
        gate = gate_sigmoid(self, self.gate(torch.cat((z, read), -1)).float())
        # A load update consumes an unordered set, never a score rank. Sort
        # its four IDs and carry the associated probabilities along. Do this
        # after the read so its original FP32 summation order stays untouched.
        weights = prob.detach()
        if self.training:
            idx, permutation = idx.sort(dim=-1)
            weights = weights.gather(-1, permutation)
        info.update(slots=idx, probs=weights, gate=gate.detach().squeeze(-1))
        return h + gate * self.out(read)

    @torch.no_grad()
    def usage(self, slots, valid):
        n, h = self.c.sem_side, self.c.sem_heads
        ids = slots.permute(2, 0, 1, 3).reshape(h, -1)
        weight = valid.flatten().float().repeat_interleave(self.top)[None].expand_as(ids)
        denom = weight[0].sum()
        counts = tuple(
            torch.zeros_like(self.b1).scatter_add_(1, side, weight) for side in (ids // n, ids % n)
        )
        return counts, denom

    @torch.no_grad()
    def commit(self, counts, denom):
        if not self.training:
            return
        for count, bias, ema in zip(counts, (self.b1, self.b2), (self.ema1, self.ema2), strict=True):
            relative = count * (self.c.sem_side / denom.clamp_min(1.0)) - 1.0
            present = denom > 0
            ema.lerp_(relative.clamp(-1.0, 4.0), 0.15 * present.float())
            updated = bias - 0.025 * (2.0 * ema).tanh()
            bias.copy_(
                torch.where(present, (updated - updated.mean(-1, keepdim=True)).clamp(-6.0, 6.0), bias)
            )

    @torch.no_grad()
    def after_step(self, slots, valid):
        if self.training:
            self.commit(*self.usage(slots, valid))
