"""Batch-one inference with prefix commits for either one or two proposals."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from v7_core import BOS, MISSING, full_probs, masks


def _last(a, n):
    return a[:, n-1:n].clone()


class Cache:
    """The verifier appends a tile once. Commit only its confirmed prefix.

    Main K/V, CopyDoc K/V and IDs are append-only until commit. Short-history
    buffers are staged separately so even a rejected BOS cannot erase context.
    HC streams are local to depth. Retain the last pair for diagnostic parity,
    never as input to the next token.
    """
    def __init__(self, m):
        self.model = m
        c, w = m.c, m.emb.weight
        self.kv = w.new_zeros(c.layers, 2, 1, c.kv, c.context, c.head, dtype=m.cache_dtype)
        self.copy_kv = w.new_zeros(2, 1, c.context, 64, dtype=m.cache_dtype)
        self.ids = torch.full((1, c.context + 2), MISSING, device=w.device, dtype=torch.long)
        self.conv = w.new_zeros(c.layers, 2, 1, 3, c.d) if m.canon else None
        self.pos = self.start = 0
        self.last_key = self.last_alignment = self.streams = None
        self.pending = None

    def reset(self):
        if self.pending is not None:
            raise ValueError("cannot reset an active transaction")
        self.pos = self.start = 0
        self.kv.zero_()
        self.copy_kv.zero_()
        self.ids.fill_(MISSING)
        if self.conv is not None:
            self.conv.zero_()
        self.last_key = self.last_alignment = self.streams = None

    def make_room(self, x):
        if self.pending is not None:
            if self.pending["pos"] != self.pos or self.pending["width"] != x.size(1):
                raise ValueError("expected exactly one verification tile")
            return
        if self.pos + x.size(1) <= self.model.c.context:
            return
        if x[0, 0].item() == BOS:
            self.reset()
            return
        # Reclaim only documents that have already ended. A live document
        # cannot slide because that changes its positional and attention history.
        cut = int(self.start.item())
        n = self.pos - cut
        if not cut or n + x.size(1) > self.model.c.context:
            raise ValueError("live document exceeds the context")
        self.kv[..., :n, :].copy_(self.kv[..., cut:self.pos, :].clone())
        self.copy_kv[:, :, :n].copy_(self.copy_kv[:, :, cut:self.pos].clone())
        self.ids[:, 2:n+2].copy_(self.ids[:, cut+2:self.pos+2].clone())
        self.kv[..., n:, :].zero_()
        self.copy_kv[:, :, n:].zero_()
        self.ids[:, :2].fill_(MISSING)
        self.ids[:, n+2:].fill_(MISSING)
        self.last_alignment = self.last_alignment[:, :, cut:].clone()
        if self.conv is not None:
            self.conv.copy_(self.conv.roll(-cut, dims=-2))
        self.start = torch.zeros_like(self.start)
        self.pos = n

    def store(self, i, k, v):
        a, b = self.kv[i].unbind()
        end = self.pos + k.size(-2)
        a[:, :, self.pos:end].copy_(k)
        b[:, :, self.pos:end].copy_(v)
        return a[:, :, :end].to(k.dtype), b[:, :, :end].to(v.dtype)

    def update_cuts(self, cuts):
        if self.pending is None:
            self.start = cuts[:, -1:].clone()
        else:
            self.pending["cuts"] = cuts

    def save_key(self, keys):
        if self.pending is None:
            self.last_key = keys[:, -1:].clone()
        else:
            self.pending["keys"] = keys

    def save_alignment(self, raw):
        if self.pending is None:
            self.last_alignment = raw[:, -1:].clone()
        else:
            self.pending["alignment"] = raw

    def save_streams(self, streams):
        if self.pending is None:
            self.streams = streams[:, -1:].clone()
        else:
            self.pending["streams"] = streams

    def _commit_taps(self, key, history, rel, n):
        # Physical cell t % 3 holds the input at position t. Commit from the
        # staged prefix only, including erasure of old cells on a committed BOS.
        base = self.pos if self.pending is None else self.pending["pos"]
        distance = rel.new_tensor([2, 1, 0])
        legal = (rel[:, n-1:n] >= distance).unsqueeze(-1)
        recent = torch.where(legal, history[:, n:n+3], 0.)
        self.conv[key].copy_(recent.roll((base+n) % 3, dims=1))

    def ordered_taps(self):
        return self.conv.roll(-(self.pos % 3), dims=-2)

    def history(self, x, layer, branch, rel):
        key = (layer, branch)
        past = self.conv[key].roll(-(self.pos % 3), dims=1)
        seq = torch.cat((past, x), 1)
        if self.pending is None:
            self._commit_taps(key, seq, rel, x.size(1))
        else:
            self.pending["taps"][key] = (seq, rel)
        return seq

    def begin(self, width):
        if (self.pending is not None or not 1 <= width <= self.model.k+1
                or self.pos + width > self.model.c.context):
            raise ValueError("invalid verification transaction")
        self.pending = dict(pos=self.pos, width=width, taps={})

    def finish(self, keep):
        p = self.pending
        if p is None or self.pos != p["pos"] + p["width"] or not 0 <= keep <= p["width"]:
            raise ValueError("no complete verification tile or wrong prefix")
        end = p["pos"] + keep
        if keep:
            self.start = _last(p["cuts"], keep)
            self.last_key = _last(p["keys"], keep)
            self.last_alignment = _last(p["alignment"][:, :, :end], keep)
            if "streams" in p:
                self.streams = _last(p["streams"], keep)
            for key, (history, rel) in p["taps"].items():
                self._commit_taps(key, history, rel, keep)
        self.ids[:, end+2:self.pos+2].fill_(MISSING)
        self.kv[..., end:self.pos, :].zero_()
        self.copy_kv[:, :, end:self.pos].zero_()
        self.pos, self.pending = end, None


class DraftCache:
    """Each application of the tied MTP block has its own causal K/V history."""
    def __init__(self, m):
        self.model = m
        c = m.c
        self.pos = self.start = 0
        self.kv = m.emb.weight.new_zeros(2, 1, c.kv, c.context, c.head, dtype=m.cache_dtype)

    def mark(self):
        return self.pos, self.start

    def rewind(self, mark):
        pos, start = mark
        if not 0 <= pos <= self.pos:
            raise ValueError("invalid draft position")
        self.kv[..., pos:self.pos, :].zero_()
        self.pos, self.start = pos, start

    def update_cuts(self, cuts):
        self.start = cuts[:, -1:].clone()

    def store(self, i, k, v):
        end = self.pos + k.size(-2)
        a, b = self.kv.unbind()
        a[:, :, self.pos:end].copy_(k)
        b[:, :, self.pos:end].copy_(v)
        return a[:, :, :end].to(k.dtype), b[:, :, :end].to(v.dtype)

    def advance(self, previous, ids, *, hidden=True):
        m, s = self.model, self.model.mtp
        if (self.pos+ids.size(1) > m.c.context or ids.size(0) != 1
                or previous.shape[:2] != ids.shape or torch.is_grad_enabled() or m.training):
            raise ValueError("drafts require batch-one inference inside context")
        rel, allowed = masks(ids, self, False)
        rope = tuple(v[rel].unsqueeze(-2) for v in m.rope.unbind())
        z = s.inputs(previous, m.emb(ids), ids)
        if hidden:
            h, _ = s.block(z, rope, allowed, self, 0)
            out = s.final(h)
        else:
            b, c = s.block, m.c
            k, v = b.kv(b.pre(z)).unflatten(-1, (2, c.kv, c.head)).unbind(2)
            k = b.rotate(b.kn(k).to(v.dtype), rope).transpose(1, 2)
            self.store(0, k, v.transpose(1, 2))
            out = None
        self.pos += ids.size(1)
        return out


def greedy_ids(m, h, info, last=False):
    p = info["pointer"]
    if last:
        h = h[:, -1:]
        p = {k: (v[:, -1:] if k != "src" and v.ndim >= 2 else v) for k, v in p.items()}
    return full_probs(m.head(h), p).argmax(-1)


class GreedyState:
    """Greedy verification. Each proposal is checked against the main CopyDoc mixture."""
    def __init__(self, model, prompt, *, draft=True):
        if model.training or torch.is_grad_enabled() or len(prompt) != 1:
            raise ValueError("use batch-one inference mode")
        self.model = model
        self.cache = Cache(model)
        h, info = model.features(prompt, cache=self.cache)
        self.next = greedy_ids(model, h, info, last=True)
        self.last = h[:, -1:].clone()
        self.one = DraftCache(model) if draft else None
        self.two = DraftCache(model) if draft and model.k == 2 else None
        self.last_draft = None
        self.accepted = self.trials = self.both = self.main_calls = 0
        if draft:
            d = self.one.advance(F.pad(h[:, :-1], (0, 0, 1, 0)), prompt, hidden=self.two is not None)
            if self.two is not None:
                self.two.advance(F.pad(d[:, :-1], (0, 0, 1, 0)), prompt, hidden=False)
                self.last_draft = d[:, -1:].clone()

    def single(self):
        token = self.next
        if self.cache.pos >= self.model.c.context:
            raise ValueError("full context")
        if self.one is not None:
            d = self.one.advance(self.last, token, hidden=self.two is not None)
            if self.two is not None:
                self.two.advance(self.last_draft, token, hidden=False)
                self.last_draft = d
        h, info = self.model.features(token, cache=self.cache)
        self.main_calls += 1
        self.next = greedy_ids(self.model, h, info)
        self.last = h
        return token

    def speculate(self, override=None):
        """One main call verifies either two or three columns. Overrides are for branch tests."""
        m, current = self.model, self.next
        if self.one is None or self.cache.pos + m.k + 1 > m.c.context:
            raise ValueError("insufficient space or draft head disabled")
        if override is not None and override.shape != (1, m.k):
            raise ValueError("invalid override shape")
        d1 = self.one.advance(self.last, current)
        a = m.head(d1).argmax(-1) if override is None else override[:, :1]
        if self.two is None:
            tile = torch.cat((current, a), 1)
        else:
            self.two.advance(self.last_draft, current, hidden=False)
            mark = self.two.mark()
            d2 = self.two.advance(d1, a)
            b = m.head(d2).argmax(-1) if override is None else override[:, 1:]
            tile = torch.cat((current, a, b), 1)

        self.cache.begin(m.k + 1)
        h, info = m.features(tile, cache=self.cache)
        choices = greedy_ids(m, h, info)
        n = 1 + int(torch.equal(choices[:, :1], a))
        if self.two is not None and n == 2:
            n += int(torch.equal(choices[:, 1:2], b))
        self.cache.finish(n)
        self.trials += 1
        self.main_calls += 1
        self.accepted += n - 1
        self.both += int(n == 3)

        if n > 1:
            accepted = self.one.advance(h[:, :n-1], tile[:, 1:n], hidden=self.two is not None)
        if self.two is not None:
            if n == 1:
                self.two.rewind(mark)
                self.last_draft = d1
            else:
                if n == 3:
                    self.two.advance(accepted[:, :1], tile[:, 2:3], hidden=False)
                self.last_draft = accepted[:, -1:].clone()
        self.last = _last(h, n)
        self.next = _last(choices, n)
        if self.one.pos != self.cache.pos or (self.two is not None and self.two.pos != self.cache.pos):
            raise RuntimeError("main and draft positions differ")
        return tile[:, :n]
