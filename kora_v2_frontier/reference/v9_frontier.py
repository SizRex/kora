"""Two-stream residual mixing, masked four-tap filters and token-local value reuse."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from v9_core import Block, DepthRoute, Linear, cpu_reference, gate_sigmoid


class CanonConv(nn.Module):
    """Four-tap depthwise Conv1d in lag order, after each branch input RMSNorm.

    Expanding the fixed taps lets Inductor fuse the BOS mask into the stencil.
    No window tensor or sequence-length loop is needed. The numerical reference
    is left-padded grouped conv1d with the kernel reversed, one document at a time.
    """

    def __init__(self, d):
        super().__init__()
        w = torch.zeros(4, d)
        w[0].fill_(1.0)
        self.weight = nn.Parameter(w)

    def forward(self, x, rel, cache=None, layer=0, branch=0):
        if cache is None:
            history = F.pad(x, (0, 0, 3, 0))
        else:
            history = cache.history(x, layer, branch, rel)
        w0, w1, w2, w3 = self.weight.unbind()
        r = rel.unsqueeze(-1)
        # rel is zero on BOS, independently of absolute offset and cache width.
        t1 = torch.where(r >= 1, history[:, 2:-1], 0.0)
        t2 = torch.where(r >= 2, history[:, 1:-2], 0.0)
        t3 = torch.where(r >= 3, history[:, :-3], 0.0)
        return x * w0 + t1 * w1 + t2 * w2 + t3 * w3


class HyperConnection(nn.Module):
    """Exact two-stream Sinkhorn solution with four independent dynamic controls.

    For a positive two-by-two kernel K, logit(p) is half the log odds ratio
    log(K00*K11/(K01*K10)). One scalar therefore spans every interior doubly
    stochastic solution. Mixing is across depth only, independently at each token.
    """

    def __init__(self, d):
        super().__init__()
        self.proj = Linear(2 * d, 4, bias=False)
        nn.init.normal_(self.proj.weight, std=0.003)

    @staticmethod
    def matrix(p):
        q = 1.0 - p
        return torch.stack((torch.cat((p, q), -1), torch.cat((q, p), -1)), -2)

    def forward(self, streams):
        z = streams.flatten(-2)
        logits = self.proj(F.rms_norm(z, (z.size(-1),), eps=1e-5)).float()
        mixing, read, write0, write1 = logits.split(1, -1)
        p = gate_sigmoid(self, mixing + 3.0)
        a = gate_sigmoid(self, read)
        w0, w1 = 2.0 * gate_sigmoid(self, write0 + 0.2), 2.0 * gate_sigmoid(self, write1 - 0.2)
        x0, x1 = streams.unbind(-2)
        return a * x0 + (1.0 - a) * x1, (p, w0, w1)

    @staticmethod
    def write(streams, controls, delta):
        p, w0, w1 = controls
        x0, x1 = streams.unbind(-2)
        q = 1.0 - p
        return torch.stack((p * x0 + q * x1 + w0 * delta, q * x0 + p * x1 + w1 * delta), -2)


def seed_streams(x):
    offset = 0.05 * x.roll(x.size(-1) // 2, dims=-1)
    return torch.stack((x + offset, x - offset), -2)


def read_streams(streams):
    a, b = streams.unbind(-2)
    return 0.6 * a + 0.4 * b


class ValueRoute(DepthRoute):
    """Extend the learned per-layer/head intercept with a token-dependent slope."""

    def __init__(self, c):
        super().__init__(c)
        self.value_slope = nn.Parameter(torch.zeros(c.kv))

    def alpha(self, v, value0):
        # v = [B,KV,T,H]. Reduce only the head features. No time reduction.
        raw = (v.float() - value0.float()).mean(-1, keepdim=True) * math.sqrt(v.size(-1))
        score = raw.double().tanh().float() if cpu_reference(self, v) else raw.tanh()
        logit = self.value_logits.view(1, -1, 1, 1) + self.value_slope.view(1, -1, 1, 1) * score
        return gate_sigmoid(self, logit).to(v.dtype)

    def mix_values(self, v, value0):
        return torch.lerp(v, value0, self.alpha(v, value0))


class FoldedNorm(nn.Module):
    """The following linear or per-channel Canon taps absorb the remaining gains."""

    def __init__(self, d, folded):
        super().__init__()
        if not 0 < folded < d:
            raise ValueError("invalid number of folded channels")
        self.weight = nn.Parameter(torch.ones(d - folded))
        self.folded = folded

    def forward(self, x):
        weight = F.pad(self.weight, (0, self.folded), value=1.0)
        return F.rms_norm(x, (x.size(-1),), weight=weight, eps=1e-5)


class FrontierBlock(Block):
    """Two depth-only connections per layer. MTP keeps the plain Block."""

    def __init__(self, c, *, width, folded, sink=False, partial=False):
        super().__init__(c)
        if not 0 < width <= self.up.out_features:
            raise ValueError("invalid ReLU2 width")
        # Match the B3 initialization and keep HC weights paired across variants.
        self.up.weight = nn.Parameter(self.up.weight[:width].detach().clone())
        self.up.out_features = width
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((torch.initial_seed() + 77001) % 2**63)
            self.down = Linear(width, c.d, bias=False)
            nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(2 * c.layers))
        self.c = replace(c, ff=width)
        self.pre = FoldedNorm(c.d, folded)
        self.canon = nn.ModuleList([CanonConv(c.d), CanonConv(c.d)])
        self.hc = nn.ModuleList([HyperConnection(c.d), HyperConnection(c.d)])
        self.sink = nn.Parameter(torch.zeros(c.heads, dtype=torch.float32)) if sink else None
        self.partial = partial

    def rotate(self, x, rope):
        if not self.partial:
            return Block.rotate(x, rope)
        # Keep the original pairs (j, j+Dh/2) and the original frequency grid.
        a, b = x.chunk(2, -1)
        n = a.size(-1) // 2
        co, si = (v[..., :n] for v in rope)
        u, v = a[..., :n], b[..., :n]
        return torch.cat((u * co - v * si, a[..., n:], v * co + u * si, b[..., n:]), -1).to(x.dtype)

    def mlp(self, z):
        return self.down(F.relu(self.up(z)).square())

    def forward(self, x, rope, allowed, cache, i, value0, route, rel):
        h, c1 = self.hc[0](x)
        z = self.canon[0](self.pre(h), rel, cache, i, 0)
        a, value0 = self.attention(z, rope, allowed, cache, i, value0, route)
        x = self.hc[0].write(x, c1, self.out(a.flatten(2)))
        h, c2 = self.hc[1](x)
        z = self.canon[1](self.post(h), rel, cache, i, 1)
        return self.hc[1].write(x, c2, self.mlp(z)), value0
