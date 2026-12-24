"""Token-local residual mixing, causal short convolution and GQA output gates."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from v10_contract import TOP_K
from v10_core import Block, Linear, gate_sigmoid
from v10_moe import RoutedExperts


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


def seed_streams(x, streams=2):
    if streams != 2:
        raise ValueError("the B3 trunk has two streams")
    offset = 0.05 * x.roll(x.size(-1) // 2, dims=-1)
    return torch.stack((x + offset, x - offset), -2)


def read_streams(streams):
    a, b = streams.unbind(-2)
    return 0.6 * a + 0.4 * b


class FrontierBlock(Block):
    """Preserve B3's per-layer RNG stream for every non-FFN parameter."""

    def __init__(self, c, base_width, width, routed_width=0):
        super().__init__(c)
        if base_width <= 0 or width <= 0 or base_width > 2 * c.ff:
            raise ValueError("invalid FFN width")
        self.relu2 = True
        self.c = replace(c, ff=width)
        scale = math.sqrt(base_width / (width + TOP_K * routed_width))
        std = 0.02 / math.sqrt(2 * c.layers) * scale
        with torch.random.fork_rng(devices=[]):
            seed = torch.initial_seed()
            if width <= base_width:
                self.up.weight = nn.Parameter(self.up.weight[:width].detach().clone())
                self.up.out_features = width
            else:
                torch.random.default_generator.manual_seed((seed + 77002) % 2**63)
                self.up = Linear(c.d, width, bias=False)
            torch.random.default_generator.manual_seed((seed + 77001) % 2**63)
            self.down = Linear(width, c.d, bias=False)
            nn.init.normal_(self.down.weight, std=std)
        self.canon = nn.ModuleList([CanonConv(c.d), CanonConv(c.d)])
        with torch.random.fork_rng(devices=[]):
            self.output_gate = Linear(c.d, c.heads, bias=False)
        self.hc = nn.ModuleList([HyperConnection(c.d), HyperConnection(c.d)])
        self.experts = None
        if routed_width:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((seed + 77003) % 2**63)
                self.experts = RoutedExperts(c.d, routed_width, std)

    def mlp(self, z):
        return self.down(F.relu(self.up(z)).square())

    def forward(self, x, rope, allowed, cache, i, value0, route, rel, *, trial=False):
        h, c1 = self.hc[0](x)
        z = self.canon[0](self.pre(h), rel, cache, i, 0)
        a, value0 = self.attention(z, rope, allowed, cache, i, value0, route)
        a = a * gate_sigmoid(self, self.output_gate(z)).unsqueeze(-1)
        x = self.hc[0].write(x, c1, self.out(a.flatten(2)))
        h, c2 = self.hc[1](x)
        z = self.canon[1](self.post(h), rel, cache, i, 1)
        delta, info = self.mlp(z), None
        if self.experts is not None:
            delta, info = self.experts(z, delta, trial=trial)
        return self.hc[1].write(x, c2, delta), value0, info
