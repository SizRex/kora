"""Token-local residual mixing, causal short convolution and GQA output gates."""
from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn
import torch.nn.functional as F

from v8_core import Block, Linear


class CanonConv(nn.Module):
    """Four-tap depthwise Conv1d in lag order, after each branch input RMSNorm.

    Expanding the fixed taps lets Inductor fuse the BOS mask into the stencil.
    No window tensor or sequence-length loop is needed. The numerical reference
    is left-padded grouped conv1d with the kernel reversed, one document at a time.
    """
    def __init__(self, d):
        super().__init__()
        w = torch.zeros(4, d)
        w[0].fill_(1.)
        self.weight = nn.Parameter(w)

    def forward(self, x, rel, cache=None, layer=0, branch=0):
        if cache is None:
            history = F.pad(x, (0, 0, 3, 0))
        else:
            history = cache.history(x, layer, branch, rel)
        w0, w1, w2, w3 = self.weight.unbind()
        r = rel.unsqueeze(-1)
        # rel is zero on BOS, independently of absolute offset and cache width.
        t1 = torch.where(r >= 1, history[:, 2:-1], 0.)
        t2 = torch.where(r >= 2, history[:, 1:-2], 0.)
        t3 = torch.where(r >= 3, history[:, :-3], 0.)
        return x * w0 + t1 * w1 + t2 * w2 + t3 * w3


class HyperConnection(nn.Module):
    """Exact two-stream Sinkhorn solution with four independent dynamic controls.

    For a positive two-by-two kernel K, logit(p) is half the log odds ratio
    log(K00*K11/(K01*K10)). One scalar therefore spans every interior doubly
    stochastic solution. Mixing is across depth only, independently at each token.
    """
    def __init__(self, d):
        super().__init__()
        self.proj = Linear(2*d, 4, bias=False)
        nn.init.normal_(self.proj.weight, std=.003)

    @staticmethod
    def matrix(p):
        q = 1. - p
        return torch.stack((torch.cat((p, q), -1), torch.cat((q, p), -1)), -2)

    def forward(self, streams):
        z = streams.flatten(-2)
        logits = self.proj(F.rms_norm(z, (z.size(-1),), eps=1e-5)).float()
        mixing, read, write0, write1 = logits.split(1, -1)
        p = (mixing + 3.).sigmoid()
        a = read.sigmoid()
        w0, w1 = 2. * (write0 + .2).sigmoid(), 2. * (write1 - .2).sigmoid()
        x0, x1 = streams.unbind(-2)
        return a*x0 + (1.-a)*x1, (p, w0, w1)

    @staticmethod
    def write(streams, controls, delta):
        p, w0, w1 = controls
        x0, x1 = streams.unbind(-2)
        q = 1. - p
        return torch.stack((p*x0 + q*x1 + w0*delta, q*x0 + p*x1 + w1*delta), -2)


def seed_streams(x):
    # Break exchange symmetry without learning an extra state or changing the mean.
    offset = .05 * x.roll(x.size(-1)//2, dims=-1)
    return torch.stack((x + offset, x - offset), -2)


def read_streams(streams):
    a, b = streams.unbind(-2)
    return .6*a + .4*b


class FrontierBlock(Block):
    """Two HC connections per layer. The draft always uses the unmodified V1 block."""
    def __init__(self, c, *, canon, gated, mhc, shrink):
        super().__init__(c)
        if shrink:
            # Slice the same seeded baseline matrices. Keep both SwiGLU halves aligned.
            width = c.ff - shrink
            if width <= 0:
                raise ValueError("FFN too narrow for the requested compensation")
            self.c = replace(c, ff=width)
            g, v = self.up.weight.detach().chunk(2)
            self.up.weight = nn.Parameter(torch.cat((g[:width], v[:width])))
            self.up.out_features = 2*width
            self.down.weight = nn.Parameter(self.down.weight[:, :width].detach().contiguous())
            self.down.in_features = width
        self.canon = nn.ModuleList([CanonConv(c.d), CanonConv(c.d)]) if canon else None
        # A5 starts with exactly the A2 gates and A3 controls at a paired seed.
        with torch.random.fork_rng(devices=[]):
            self.output_gate = Linear(c.d, c.heads, bias=False) if gated else None
        self.hc = nn.ModuleList([HyperConnection(c.d), HyperConnection(c.d)]) if mhc else None

    def forward(self, x, rope, allowed, cache, i, value0, route, rel):
        if self.hc is not None:
            h, c1 = self.hc[0](x)
        else:
            h = x
        z = self.pre(h)
        if self.canon is not None:
            z = self.canon[0](z, rel, cache, i, 0)
        # V1 already normalizes each Q and K head before RoPE inside attention().
        a, value0 = self.attention(z, rope, allowed, cache, i, value0, route)
        if self.output_gate is not None:
            a = a * self.output_gate(z).sigmoid().unsqueeze(-1)
        dx = self.out(a.flatten(2))
        if self.hc is not None:
            x = self.hc[0].write(x, c1, dx)
            h, c2 = self.hc[1](x)
        else:
            x = h = x + dx
        z = self.post(h)
        if self.canon is not None:
            z = self.canon[1](z, rel, cache, i, 1)
        dx = self.mlp(z)
        x = self.hc[1].write(x, c2, dx) if self.hc is not None else x + dx
        return x, value0
