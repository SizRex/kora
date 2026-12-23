"""Token-local residual mixing, causal short convolution and GQA output gates."""
from __future__ import annotations

from dataclasses import replace
import math

import torch
from torch import nn
import torch.nn.functional as F

from v8_core import Block, DepthRoute, Linear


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


class StreamControl(Linear):
    """Stabilize thin CPU GEMMs across uneven decode tiles; keep training and CUDA unchanged."""
    def forward(self, x):
        if (not self.training and not torch.is_grad_enabled() and x.device.type == "cpu"
                and x.size(0) == 1 and x.dtype == torch.float32):
            # Only the small HC4 and attention-control projections accumulate
            # in double. The residual, Sinkhorn iterations and FP32 KV stay FP32.
            return F.linear(x.double(), self.weight.double()).float()
        return super().forward(x)


class SinkhornConnection(nn.Module):
    """Four streams. One dynamic matrix, read vector and write vector per token."""
    def __init__(self, d):
        super().__init__()
        self.proj = StreamControl(4*d, 24, bias=False)
        nn.init.normal_(self.proj.weight, std=.003)
        self.register_buffer("prior", 3.5 * torch.eye(4), persistent=False)
        self.register_buffer("bias", torch.tensor([.3, .1, -.1, -.3]), persistent=False)

    @staticmethod
    def matrix(logits):
        """Six FP32 Sinkhorn-Knopp iterations with a nonnegative marginal repair.

        Six iterations alone need not balance a near-permutation or a collapsed
        column. After the last column normalization, subtracting each row's
        mean surplus preserves the columns. If any entry falls below zero,
        blend minimally toward uniform. All operations are local to one 4x4.
        """
        p = logits.float().clamp(-12., 12.).exp()
        for _ in range(6):
            p = p / p.sum(-1, keepdim=True)
            p = p / p.sum(-2, keepdim=True)
        p = p + .25 * (1. - p.sum(-1, keepdim=True))
        lift = (-p.amin(dim=(-2, -1), keepdim=True)).clamp_min(0.)
        return (p + lift) / (1. + 4.*lift)

    def controls(self, streams):
        z = streams.flatten(-2)
        logits = self.proj(F.rms_norm(z, (z.size(-1),), eps=1e-5)).float()
        mixing, read, write = logits.split((16, 4, 4), -1)
        p = self.matrix(mixing.unflatten(-1, (4, 4)) + self.prior)
        return p, read.softmax(-1).unsqueeze(-1), 2.*(write + self.bias).sigmoid().unsqueeze(-1)

    def forward(self, streams):
        p, pre, post = self.controls(streams)
        return (pre * streams).sum(-2), (p, post)

    @staticmethod
    def write(streams, controls, delta):
        # Four broadcasts fuse into one stencil. Never materialize [B,T,4,4,D].
        p, post = controls
        a, b, c, d = streams.unbind(-2)
        mixed = (p[..., :1] * a.unsqueeze(-2) + p[..., 1:2] * b.unsqueeze(-2)
                 + p[..., 2:3] * c.unsqueeze(-2) + p[..., 3:] * d.unsqueeze(-2))
        return mixed + post * delta.unsqueeze(-2)


def seed_streams(x, streams):
    offset = .05 * x.roll(x.size(-1)//2, dims=-1)
    if streams == 2:
        return torch.stack((x + offset, x - offset), -2)
    other = .05 * x.roll(x.size(-1)//4, dims=-1)
    return torch.stack((x + offset, x - offset, x + other, x - other), -2)


def read_streams(streams):
    if streams.size(-2) == 2:
        a, b = streams.unbind(-2)
        return .6*a + .4*b
    a, b, c, d = streams.unbind(-2)
    return .3*a + .2*b + .3*c + .2*d


class ValueRoute(DepthRoute):
    """Extend A5's learned per-layer/head intercept with a token-dependent slope."""
    def __init__(self, c):
        super().__init__(c)
        self.value_slope = nn.Parameter(torch.zeros(c.kv))

    def alpha(self, v, value0):
        # v = [B,KV,T,H]. Reduce only the head features. No time reduction.
        score = ((v.float()-value0.float()).mean(-1, keepdim=True) * math.sqrt(v.size(-1))).tanh()
        logit = self.value_logits.view(1, -1, 1, 1) + self.value_slope.view(1, -1, 1, 1) * score
        return logit.sigmoid().to(v.dtype)

    def mix_values(self, v, value0):
        return torch.lerp(v, value0, self.alpha(v, value0))


class FoldedNorm(nn.Module):
    """Only learn gains not already budgeted by another control in this block.

    Each channel of this RMSNorm feeds only its own four Canon coefficients.
    Multiplication by a constant gain commutes with the full causal filter, so
    a missing gain can be folded into those four coefficients exactly.
    """
    def __init__(self, d, folded):
        super().__init__()
        if not 0 < folded < d:
            raise ValueError("invalid number of folded channels")
        self.weight = nn.Parameter(torch.ones(d - folded))
        self.folded = folded

    def forward(self, x):
        weight = F.pad(self.weight, (0, self.folded), value=1.)
        return F.rms_norm(x, (x.size(-1),), weight=weight, eps=1e-5)


class FrontierBlock(Block):
    """Two depth-only connections per layer. MTP keeps the original V1 block."""
    def __init__(self, c, *, gated, streams, shrink, relu2, folded=0):
        super().__init__(c)
        width = c.ff - shrink
        if width <= 0 or width % 2:
            raise ValueError("compensated SwiGLU width must be even and positive")
        self.relu2 = relu2
        if relu2:
            width = 3*width//2
            # Reuse the paired input initialization. Give the wider down map
            # a separate random stream without changing the HC or gate seed.
            self.up.weight = nn.Parameter(self.up.weight[:width].detach().clone())
            self.up.out_features = width
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((torch.initial_seed()+77001) % 2**63)
                self.down = Linear(width, c.d, bias=False)
                nn.init.normal_(self.down.weight, std=.02/math.sqrt(2*c.layers))
        elif shrink:
            g, v = self.up.weight.detach().chunk(2)
            self.up.weight = nn.Parameter(torch.cat((g[:width], v[:width])))
            self.up.out_features = 2*width
            self.down.weight = nn.Parameter(self.down.weight[:, :width].detach().contiguous())
            self.down.in_features = width
        self.c = replace(c, ff=width)
        if folded:
            self.pre = FoldedNorm(c.d, folded)
        self.canon = nn.ModuleList([CanonConv(c.d), CanonConv(c.d)])
        with torch.random.fork_rng(devices=[]):
            gate = Linear if streams == 2 else StreamControl
            self.output_gate = gate(c.d, c.heads, bias=False) if gated else None
        router = HyperConnection if streams == 2 else SinkhornConnection
        self.hc = nn.ModuleList([router(c.d), router(c.d)])

    def mlp(self, z):
        if self.relu2:
            return self.down(F.relu(self.up(z)).square())
        return super().mlp(z)

    def forward(self, x, rope, allowed, cache, i, value0, route, rel):
        h, c1 = self.hc[0](x)
        z = self.canon[0](self.pre(h), rel, cache, i, 0)
        a, value0 = self.attention(z, rope, allowed, cache, i, value0, route)
        if self.output_gate is not None:
            a = a * self.output_gate(z).sigmoid().unsqueeze(-1)
        x = self.hc[0].write(x, c1, self.out(a.flatten(2)))
        h, c2 = self.hc[1](x)
        z = self.canon[1](self.post(h), rel, cache, i, 1)
        return self.hc[1].write(x, c2, self.mlp(z)), value0
