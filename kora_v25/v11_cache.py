"""Batch-one inference with transactional prefix commits for a single draft."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from v11_core import BOS, MISSING, full_probs, masks


def _last(a, n):
    return a[:, n - 1 : n].clone()


class Cache:
    """The verifier appends a tile once. Commit only its confirmed prefix.

    Global K/V, CopyDoc K/V and IDs append until commit. Window K/V writes and short-history
    buffers are staged separately so even a rejected BOS cannot erase context.
    HC streams are local to depth. Retain the last streams for diagnostic parity,
    never as input to the next token.
    """

    def __init__(self, m):
        self.model = m
        c, w = m.c, m.emb.weight
        lengths = [min(m.window, c.context) if i in m.local_layers else c.context
                   for i in range(c.layers)]
        # Every view points into one compact slab. No full-size local shadow exists.
        sizes = [2 * c.kv * length * c.head for length in lengths]
        self.kv = w.new_zeros(sum(sizes), dtype=m.cache_dtype)
        if not m.local_layers:
            self.kv = self.kv.view(c.layers, 2, 1, c.kv, c.context, c.head)
        self.layers = tuple(
            part.view(2, 1, c.kv, length, c.head)
            for part, length in zip(self.kv.flatten().split(sizes), lengths, strict=True)
        )
        self.copy_kv = None if m.vanilla else w.new_zeros(2, 1, c.context, 64, dtype=m.cache_dtype)
        self.ids = torch.full((1, c.context + 2), MISSING, device=w.device, dtype=torch.long)
        self.fast = None if m.fast is None else w.new_zeros(1, *m.fast.shape, dtype=m.cache_dtype)
        self.conv = w.new_zeros(c.layers, 2, 1, 3, c.d) if m.canon else None
        self.pos = self.start = 0
        self.last_key = self.last_alignment = self.streams = None
        self.pending = None

    def reset(self):
        if self.pending is not None:
            raise ValueError("cannot reset an active transaction")
        self.pos = self.start = 0
        self.kv.zero_()
        if self.fast is not None:
            self.fast.zero_()
        if self.copy_kv is not None:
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
        for i, kv in enumerate(self.layers):
            first = max(0, n - kv.size(-2))
            index = torch.arange(first, n, device=kv.device)
            kept = kv.index_select(-2, (index + cut) % kv.size(-2))
            kv.zero_()
            kv.index_copy_(-2, index % kv.size(-2), kept)
        if self.copy_kv is not None:
            self.copy_kv[:, :, :n].copy_(self.copy_kv[:, :, cut : self.pos].clone())
        self.ids[:, 2 : n + 2].copy_(self.ids[:, cut + 2 : self.pos + 2].clone())
        if self.copy_kv is not None:
            self.copy_kv[:, :, n:].zero_()
            self.last_alignment = self.last_alignment[:, :, cut:].clone()
        self.ids[:, :2].fill_(MISSING)
        self.ids[:, n + 2 :].fill_(MISSING)
        if self.conv is not None:
            self.conv.copy_(self.conv.roll(-cut, dims=-2))
        self.start = torch.zeros_like(self.start)
        self.pos = n

    def _write_window(self, i, start, rows):
        ring = self.layers[i]
        width = ring.size(-2)
        end = start + rows.size(-2)
        first = max(start, end - width)
        cells = torch.arange(first, end, device=ring.device) % width
        ring.index_copy_(-2, cells, rows[..., first - start:, :])

    def chronological(self, i):
        if self.pending is not None:
            raise ValueError("commit a prefix before inspecting the ring")
        cache = self.layers[i]
        width = cache.size(-2)
        first = max(0, self.pos - width)
        return cache.index_select(-2, torch.arange(first, self.pos, device=cache.device) % width)

    def store(self, i, k, v):
        if i in self.model.local_layers:
            ring = self.layers[i]
            first = max(0, self.pos - ring.size(-2) + 1)
            cells = torch.arange(first, self.pos, device=ring.device) % ring.size(-2)
            # Materialize the old interval before any write, even on a long prefill.
            past = ring.index_select(-2, cells)
            rows = torch.stack((k, v)).to(ring.dtype)
            if self.pending is None:
                self._write_window(i, self.pos, rows)
            else:
                self.pending["windows"][i] = rows
            return torch.cat((past, rows), -2).to(k.dtype).unbind()
        a, b = self.layers[i].unbind()
        end = self.pos + k.size(-2)
        a[:, :, self.pos : end].copy_(k)
        b[:, :, self.pos : end].copy_(v)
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

    def save_fast(self, end, first):
        # The committed state remains untouched until finish(). At most two
        # prefix candidates are live, even when a rejected token is BOS.
        if self.pending is None:
            self.fast.copy_(end)
        else:
            rows = (end,) if first is None else (first, end)
            self.pending["fast"] = tuple(s.to(self.fast.dtype).clone() for s in rows)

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
        legal = (rel[:, n - 1 : n] >= distance).unsqueeze(-1)
        recent = torch.where(legal, history[:, n : n + 3], 0.0)
        self.conv[key].copy_(recent.roll((base + n) % 3, dims=1))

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
        if (
            self.pending is not None
            or not 1 <= width <= self.model.k + 1
            or self.pos + width > self.model.c.context
        ):
            raise ValueError("invalid verification transaction")
        self.pending = dict(pos=self.pos, width=width, taps={}, windows={})

    def finish(self, keep):
        p = self.pending
        if p is None or self.pos != p["pos"] + p["width"] or not 0 <= keep <= p["width"]:
            raise ValueError("no complete verification tile or wrong prefix")
        end = p["pos"] + keep
        if keep:
            self.start = _last(p["cuts"], keep)
            if self.fast is not None:
                self.fast.copy_(p["fast"][keep - 1])
            if self.copy_kv is not None:
                self.last_key = _last(p["keys"], keep)
                self.last_alignment = _last(p["alignment"][:, :, :end], keep)
            if "streams" in p:
                self.streams = _last(p["streams"], keep)
            for key, (history, rel) in p["taps"].items():
                self._commit_taps(key, history, rel, keep)
        self.ids[:, end + 2 : self.pos + 2].fill_(MISSING)
        for i, kv in enumerate(self.layers):
            if i in self.model.local_layers:
                if keep:
                    self._write_window(i, p["pos"], p["windows"][i][..., :keep, :])
            else:
                kv[..., end : self.pos, :].zero_()
        if self.copy_kv is not None:
            self.copy_kv[:, :, end : self.pos].zero_()
        self.pos, self.pending = end, None


class DraftCache:
    """Each application of the tied MTP block has its own causal K/V history."""

    def __init__(self, m):
        if not m.k:
            raise ValueError("draft cache unavailable")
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
        self.kv[..., pos : self.pos, :].zero_()
        self.pos, self.start = pos, start

    def update_cuts(self, cuts):
        self.start = cuts[:, -1:].clone()

    def store(self, i, k, v):
        end = self.pos + k.size(-2)
        a, b = self.kv.unbind()
        a[:, :, self.pos : end].copy_(k)
        b[:, :, self.pos : end].copy_(v)
        return a[:, :, :end].to(k.dtype), b[:, :, :end].to(v.dtype)

    def advance(self, previous, ids, *, hidden=True):
        m, s = self.model, self.model.mtp
        if (
            self.pos + ids.size(1) > m.c.context
            or ids.size(0) != 1
            or previous.shape[:2] != ids.shape
            or torch.is_grad_enabled()
            or m.training
        ):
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
        if p is not None:
            p = {k: (v[:, -1:] if k != "src" and v.ndim >= 2 else v) for k, v in p.items()}
    return full_probs(m.head(h), p).argmax(-1)


class GreedyState:
    """Greedy verification. Each proposal is checked against the main model distribution."""

    def __init__(self, model, prompt, *, draft=True):
        if model.training or torch.is_grad_enabled() or len(prompt) != 1:
            raise ValueError("use batch-one inference mode")
        self.model = model
        self.cache = Cache(model)
        h, info = model.features(prompt, cache=self.cache)
        self.next = greedy_ids(model, h, info, last=True)
        self.last = h[:, -1:].clone()
        draft = draft and bool(model.k)
        self.one = DraftCache(model) if draft else None
        self.accepted = self.trials = self.main_calls = 0
        if draft:
            self.one.advance(F.pad(h[:, :-1], (0, 0, 1, 0)), prompt, hidden=False)

    def single(self):
        token = self.next
        if self.cache.pos >= self.model.c.context:
            raise ValueError("full context")
        if self.one is not None:
            self.one.advance(self.last, token, hidden=False)
        h, info = self.model.features(token, cache=self.cache)
        self.main_calls += 1
        self.next = greedy_ids(self.model, h, info)
        self.last = h
        return token

    def speculate(self, override=None):
        """One main call verifies the current token and one proposed continuation."""
        m, current = self.model, self.next
        if self.one is None or self.cache.pos + 2 > m.c.context:
            raise ValueError("insufficient space or draft head disabled")
        if override is not None and override.shape != (1, 1):
            raise ValueError("invalid override shape")
        draft = self.one.advance(self.last, current)
        proposal = m.head(draft).argmax(-1) if override is None else override
        tile = torch.cat((current, proposal), 1)
        self.cache.begin(2)
        h, info = m.features(tile, cache=self.cache)
        choices = greedy_ids(m, h, info)
        accepted = torch.equal(choices[:, :1], proposal)
        n = 1 + int(accepted)
        self.cache.finish(n)
        self.trials += 1
        self.main_calls += 1
        self.accepted += int(accepted)
        if accepted:
            self.one.advance(h[:, :1], proposal, hidden=False)
        self.last = _last(h, n)
        self.next = _last(choices, n)
        if self.one.pos != self.cache.pos:
            raise RuntimeError("main and draft positions differ")
        return tile[:, :n]
