"""Step 9. Paired V1 LatinXOR models, including one shared draft transformer."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

# CPU oracle. The Step 9 name lookup is restricted to the A5 constructor.
NAMES = ('A0', 'A1', 'A2', 'A3', 'A4', 'A5_KoraV21_Combo')


def select_models(tokens):
    if tokens != [NAMES[5]]:
        raise ValueError("the archived constructor is restricted to A5")
    return tokens

from v8_core import (BOS, C, V, CopyDoc, DepthRoute, MTP, PrefixRouting, Static,
                     chunked_loss_ce, commit_readers, full_probs, history_ids,
                     likelihood, linear, masks, norm)
from a5_frontier import FrontierBlock, read_streams, seed_streams
from v8_semantic import SharedSemBank, Semantic


@dataclass(frozen=True)
class Config:
    vocab: int = V
    d: int = 512
    layers: int = 12
    heads: int = 8
    kv: int = 4
    ff: int = 1536
    context: int = C
    theta: int = 50000
    bi: int = 65536
    tri: int = 65536
    mem: int = 64
    static_layers: tuple = (1, 10)
    dropout: float = .15
    readers: tuple = (3, 6, 9)
    sem_heads: int = 4
    sem_side: int = 64
    sem_key: int = 32
    sem_value: int = 64
    sem_lambda: float = .5
    pointer_dropout: float = .10
    base_anchor: float = .08
    depth_stride: int = 3
    mtp_weight: float = .30
    chunk_tokens: int = 1024
    z_loss: float = 1e-4

    def __post_init__(self):
        if self.sem_side < 1 or self.sem_side & (self.sem_side - 1):
            raise ValueError("sem_side must be a power of two")
        if self.layers != 12 or self.d % self.heads or self.head % 2 or self.heads % self.kv:
            raise ValueError("invalid logical depth or GQA configuration")
        if self.vocab != V or self.sem_key < 8 or self.ff <= 0 or self.context < 2:
            raise ValueError("invalid vocabulary, context, FFN or semantic key size")
        if not math.isfinite(self.sem_lambda) or not 1 <= self.chunk_tokens <= 2048:
            raise ValueError("invalid correction strength or CE tile")

    @property
    def head(self):
        return self.d // self.heads


def draft_targets(y, relative, depth):
    """Align the auxiliary teacher-forced loss to its last known token.

    At column s, draft 1 originates at s-1 and predicts token s+1. Draft 2
    originates at s-2 and predicts s+1 via draft 1 at s-1. A BOS or window
    edge between origin and known token makes that path invalid.
    """
    return y.masked_fill((relative < depth) | (y == BOS), -100)


class Model(nn.Module):
    def __init__(self, name, c=Config()):
        super().__init__()
        self.name, = select_models([name])
        self.c = c
        self.variant = NAMES.index(self.name)
        self.canon = self.variant in (1, 5)
        self.gated = self.variant in (2, 5)
        self.mhc = self.variant in (3, 5)
        self.k = 2 if self.variant == 4 else 1
        self.sem_mode = "xor"
        self.use_muon = self.use_shared = True
        self.anchor = c.base_anchor
        self.pack_documents = None
        self.cache_dtype = torch.float32
        self.emb = nn.Embedding(V + 1, c.d)
        nn.init.normal_(self.emb.weight, std=.02)
        self.layers = nn.ModuleList()
        self.final = norm(c.d)
        seed = torch.initial_seed()
        # One SwiGLU unit costs 3*d parameters. At d=512 each 32-unit
        # reduction pays exactly 49,152 weights across the logical depth.
        reductions = {11: 32*int(self.canon), 10: 4*c.heads*int(self.gated),
                      8: 32*int(self.mhc), 9: 32*int(self.mhc)}
        with torch.random.fork_rng(devices=[]):
            def reseed(offset):
                torch.random.default_generator.manual_seed((seed + offset) % 2**63)
            for i in range(c.layers):
                reseed(2000 + i)
                self.layers.append(FrontierBlock(c, canon=self.canon, gated=self.gated,
                                                 mhc=self.mhc, shrink=reductions.get(i, 0)))
            reseed(101)
            self.memory = Static(c)
            for table in self.memory.tables:
                nn.init.normal_(table.weight, std=.02)
            reseed(213)
            self.bank = SharedSemBank(c, self.sem_mode)
            reseed(214)
            self.semantic = nn.ModuleDict({str(i): Semantic(c, self.sem_mode) for i in c.readers})
            reseed(317)
            self.pointer = CopyDoc(c)
            reseed(911)
            self.depth = nn.ModuleDict({str(i): DepthRoute(c) for i in range(1, c.layers)})
            reseed(1411)
            self.mtp = MTP(c)
        phase = torch.arange(c.context, dtype=torch.float32)[:, None] * c.theta**(
            -torch.arange(0, c.head, 2, dtype=torch.float32) / c.head)
        self.register_buffer("rope", torch.stack((phase.cos(), phase.sin())), persistent=False)

    def make_cache(self, draft=False):
        from v8_cache import Cache, DraftCache
        return DraftCache(self) if draft else Cache(self)

    def features(self, ids, cache=None, isolated=None, stable_decode=False,
                 addresses_only=False, prepared=None):
        if ids.ndim != 2 or not 0 < ids.size(1) <= self.c.context:
            raise ValueError("empty input or context overflow")
        if cache is not None:
            if (cache.model is not self or self.training or torch.is_grad_enabled()
                    or ids.size(0) != 1 or torch.is_autocast_enabled(ids.device.type)
                    or prepared is not None):
                raise ValueError("cache requires batch-one inference and its own mask")
            cache.make_room(ids)
        a, b = history_ids(ids, cache)
        rel, allowed = prepared if prepared is not None else masks(ids, cache, isolated)
        rope = tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())
        x = self.emb(ids)
        mem = self.memory(a, b, ids)
        info = {"semantic": {}, "depth": {}}
        replay = None
        if (not self.training and (stable_decode or cache is not None) and len(ids) == 1
                and ids.size(1) < self.c.context and not addresses_only and not torch.compiler.is_compiling()):
            replay = PrefixRouting(self, ids, cache)
        value0 = checkpoints = None
        if self.mhc:
            x = seed_streams(x)
        for i, block in enumerate(self.layers):
            h = read_streams(x) if self.mhc else x
            before = h
            if i % self.c.depth_stride == 0:
                anchor = F.rms_norm(h.float(), (self.c.d,), eps=1e-5).unsqueeze(-2)
                checkpoints = anchor if i == 0 else torch.cat((checkpoints, anchor), -2)
            route = None
            if i:
                route = self.depth[str(i)]
                h, info["depth"][str(i)] = route(h, checkpoints)
            if i in self.c.static_layers:
                h = self.memory.inject(h, mem, self.c.static_layers.index(i))
            if str(i) in self.semantic:
                detail = {}
                h = self.semantic[str(i)](h, detail, self.bank, replay, str(i))
                info["semantic"][str(i)] = detail
                if addresses_only and i == self.c.readers[-1]:
                    return None, info
            # The same correction goes to both streams. No data are carried
            # between time positions by DepthRoute, Engram reads or HC.
            x = x + (h-before).unsqueeze(-2) if self.mhc else h
            x, value0 = block(x, rope, allowed, cache, i, value0, route, rel)
        info["address_replays"] = int(replay is not None and replay.addresses is not None)
        if self.mhc:
            if cache is not None:
                cache.save_streams(x)
            x = read_streams(x)
        h = self.final(x)
        info["pointer"] = self.pointer(h, ids, a, b, allowed, cache)
        if cache is not None:
            cache.pos += ids.size(1)
        return h, info

    def head(self, h):
        return linear(h, self.emb.weight[:V])

    def forward(self, x, labels=None, *, cache=None, isolated=None, prepared=None):
        if labels is not None:
            if cache is not None:
                raise ValueError("training cannot mutate the decode cache")
            return self.objective(x, labels, isolated, prepared)
        h, info = self.features(x, cache, isolated, stable_decode=not self.training, prepared=prepared)
        prob = full_probs(self.head(h), info["pointer"])
        return prob.clamp_min(torch.finfo(torch.float32).tiny).log(), info

    def nll(self, x, y, isolated=None):
        h, info = self.features(x, isolated=isolated)
        mix, base = likelihood(h, self.emb.weight[:V], y, info["pointer"], self.c.chunk_tokens)
        return mix, base, info

    def drafts(self, h, x, prepared):
        first = self.mtp(h, x, self, prepared=prepared)
        if self.k == 2:
            return first, self.mtp(first, x, self, prepared=prepared)
        return (first,)

    def objective(self, x, y, isolated=None, prepared=None):
        if prepared is None:
            prepared = masks(x, None, isolated, self.pack_documents if self.training else None)
        h, info = self.features(x, isolated=isolated, prepared=prepared)
        z = self.c.z_loss if self.training else 0.
        weight = self.emb.weight[:V]
        y = y.masked_fill(y == BOS, -100)
        mix, base, penalty = likelihood(h, weight, y, info["pointer"], self.c.chunk_tokens, z_loss=z)
        n = (y >= 0).sum().clamp_min(1)
        # One or two static graph branches. Keep a fixed total draft coefficient.
        losses = tuple(chunked_loss_ce(dh, weight, draft_targets(y, prepared[0], k),
                                       self.c.chunk_tokens, z_loss=z)
                       for k, dh in enumerate(self.drafts(h, x, prepared), 1))
        draft = losses[0] if self.k == 1 else .5*(losses[0] + losses[1])
        main, anchor = (mix + penalty).sum() / n, base.sum() / n
        info["draft_losses"] = torch.stack(losses).detach()
        info["loss_parts"] = torch.stack((main, anchor, draft)).detach()
        return main + self.anchor * anchor + self.c.mtp_weight * draft, info

    @torch.no_grad()
    def after_optimizer_step(self, info, valid):
        slots = {key: row["slots"] for key, row in info["semantic"].items()}
        commit_readers(self.semantic, slots, valid, True)
