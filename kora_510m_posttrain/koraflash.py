"""One-proposal, no-hint KoraFlash adapter with detached five-tap history."""

from __future__ import annotations

import posttrain_common  # Configure the read-only production import before torch.
import torch
import torch.nn.functional as F
from torch import nn

from model_510m import EPS, Transformer, matrix, norm, rotate


def rms0(x):
    return F.rms_norm(x.float(), (x.size(-1),), eps=EPS)


class KoraFlash(nn.Module):
    """The causal joint production MTP is a different, independently preserved head."""

    history = 256

    def __init__(self, c):
        super().__init__()
        if len(c.anchors) != 5:
            raise ValueError("This KoraFlash profile requires five real pre-route RMS anchors")
        self.c = c
        self.fuse = matrix(5 * c.d, c.d)
        self.slot = nn.Parameter(torch.empty(9, c.d))
        self.mask = nn.Parameter(torch.empty(c.d))
        self.block = Transformer(c, 2 * c.d)
        self.final = norm(c.d)
        # Keep the spec layout. Hints and the uncalibrated scheduler never affect q.
        self.hint_gate = nn.Linear(10, 1)
        self.survival = nn.Linear(c.d + 16, 1)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(self.hint_gate.weight)
        nn.init.constant_(self.hint_gate.bias, -2.)
        nn.init.zeros_(self.survival.bias)
        nn.init.normal_(self.slot, std=0.02)
        nn.init.normal_(self.mask, std=0.02)
        phase = torch.arange(c.context + 1, dtype=torch.float32)[:, None] * (
            c.theta ** (-torch.arange(0, c.head // 2, 2, dtype=torch.float32) / c.head))
        self.register_buffer("rope", torch.stack((phase.cos(), phase.sin())), persistent=False)
        self.train_draft()

    def train_draft(self):
        self.train().requires_grad_(True)
        self.hint_gate.requires_grad_(False)
        self.survival.requires_grad_(False)

    def metadata(self):
        return dict(family="koraflash_masked_block_v1", proposals=1, capacity=1, layers=1,
                    tap_ids=list(self.c.anchors), tap_stage="pre_route_rms0", tap_dtype="float32",
                    rms_eps=EPS, heads=self.c.heads, kv=self.c.kv, head_dim=self.c.head,
                    ffn=2 * self.c.d, history=self.history, hints=False, calibration="unfitted",
                    tied_output="emb.weight", parameters=sum(p.numel() for p in self.parameters()))

    def angles(self, rel):
        return tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())

    def project(self, taps, rel):
        """One history projection per committed position. No target gradient path."""
        if taps.shape[-2:] != (5, self.c.d) or taps.shape[:-2] != rel.shape:
            raise ValueError("KoraFlash history dimensions do not match the five-tap contract")
        z = rms0(self.fuse(taps.detach().flatten(-2)))
        k, v = self.block.kv(z).unflatten(-1, (2, self.c.kv, self.c.head)).unbind(-3)
        return rotate(self.block.kn(k.float()).to(v.dtype), self.angles(rel)), v

    def propose(self, embedding, rel, k, v, valid, weight):
        """A separate bidirectional two-row island per anchor, with no clean future."""
        b, c = self.block, self.c
        x = torch.stack((rms0(embedding.detach()) + self.slot[0],
                         (rms0(self.mask) + self.slot[1]).expand_as(embedding)), 1)
        rope = self.angles(torch.stack((rel, rel + 1), -1))
        z = b.pre(x)
        bk, bv = b.kv(z).unflatten(-1, (2, c.kv, c.head)).unbind(-3)
        q = rotate(b.qn(b.q(z).unflatten(-1, (c.heads, c.head)).float()).to(bv.dtype), rope)
        bk = rotate(b.kn(bk.float()).to(bv.dtype), rope)
        keys = torch.cat((k.to(bv.dtype), bk), 1).transpose(1, 2)
        values = torch.cat((v.to(bv.dtype), bv), 1).transpose(1, 2)
        mask = F.pad(valid, (0, 2), value=True)[:, None, None, :]
        repeats = c.heads // c.kv
        out = F.scaled_dot_product_attention(q.transpose(1, 2), keys.repeat_interleave(repeats, 1),
                                             values.repeat_interleave(repeats, 1), attn_mask=mask)
        x = x + b.out(out.transpose(1, 2).flatten(2))
        x = x + b.mlp(b.post(x))
        return F.linear(self.final(x[:, 1]), weight.detach()).float()

    def forward(self, weight, ids, info, rows, cols, *, projected=None):
        """Score x[t+1] from the known x[t] and same-document taps strictly before t."""
        rel = info["rel"]
        pos = rel[rows, cols]
        if projected is None:
            projected = self.project(info["taps"], rel)
        lags = torch.arange(min(self.history, ids.size(1)), 0, -1, device=ids.device)
        at = (cols[:, None] - lags).clamp_min(0)
        valid = lags <= pos[:, None]
        k, v = (s[rows[:, None], at] for s in projected)
        return self.propose(F.embedding(ids[rows, cols], weight.detach()), pos, k, v, valid, weight)

    def pending(self, weight, token, rel, history):
        k, v = history
        lags = torch.arange(k.size(1), 0, -1, device=token.device)
        valid = lags <= rel[:, None]
        return self.propose(F.embedding(token, weight.detach()), rel, k, v, valid, weight)
