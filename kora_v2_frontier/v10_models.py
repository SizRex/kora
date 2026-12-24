"""Step 15. Kora v3 Unified Frontier Arena, D0 through D4."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from v10_contract import NAMES as NAMES
from v10_contract import select_models
from v10_core import (
    BOS,
    MTP,
    C,
    DepthRoute,
    CopyDoc,
    PrefixRouting,
    Static,
    V,
    chunked_loss_ce,
    commit_readers,
    full_probs,
    history_ids,
    likelihood,
    linear,
    masks,
    norm,
)
from v10_frontier import (
    SinglePassHC,
    FrontierBlock,
    ValueRoute,
    read_streams,
    seed_streams,
)
from v10_semantic import Semantic, SharedSemBank
from v10_fast import FastWeight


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
    dropout: float = 0.15
    readers: tuple = (3, 6, 9)
    sem_heads: int = 4
    sem_side: int = 64
    sem_key: int = 32
    sem_value: int = 64
    sem_lambda: float = 0.5
    pointer_dropout: float = 0.10
    base_anchor: float = 0.08
    depth_stride: int = 3
    mtp_weight: float = 0.30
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

    At column s, draft 1 originates at s-1 and predicts token s+1. A BOS
    or window edge between origin and known token makes that path invalid.
    """
    return y.masked_fill((relative < depth) | (y == BOS), -100)


class Model(nn.Module):
    def __init__(self, name, c=Config()):
        super().__init__()
        (self.name,) = select_models([name])
        self.variant = self.name[:2]
        self.c = c
        self.vanilla = False  # The shared evaluator always enables CopyDoc here.
        self.canon = self.mhc = self.relu2 = self.normuon = self.cwd = True
        self.unet = self.variant == "D0"
        self.balanced = self.variant in ("D2", "D3", "D4")
        self.streams = 4 if self.variant == "D3" else 2
        self.k = 1
        self.sem_mode = "xor"
        self.use_muon = True
        self.anchor = c.base_anchor
        self.pack_documents = None
        self.emb = nn.Embedding(V + 1, c.d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList()
        self.final = norm(c.d)
        self.semantic = nn.ModuleDict()
        self.depth = nn.ModuleDict()
        self.skip_gates = None
        seed = torch.initial_seed()

        with torch.random.fork_rng(devices=[]):

            def reseed(offset):
                torch.random.default_generator.manual_seed((seed + offset) % 2**63)

            if self.unet:
                self.skip_gates = nn.ParameterList(
                    nn.Parameter(torch.zeros(2)) for _ in range(c.layers // 2)
                )
            for i in range(c.layers):
                reseed(2000 + i)
                shrink = 32 if i in (8, 9, 11) or (not self.unet and i == 10) else 0
                width = 3 * (c.ff - shrink) // 2
                folded = (c.kv * int(i > 0) + 2 * int(i < c.layers // 2)) if self.unet else 0
                if self.streams == 4:
                    # 24 predictors, each with (4*24 - 2*4)*d more entries.
                    # Exchange 1,056 ReLU2 units for them. All widths align to 32.
                    width = 3 * c.ff // 2 - (128 if i in (8, 9, 11) else 96)
                if self.variant == "D4" and i == c.readers[-1]:
                    # The corresponding channelwise gains commute with Canon.
                    folded = 3 * c.sem_heads
                self.layers.append(FrontierBlock(
                    c, width=width, folded=folded, partial=not self.unet,
                    gated=not self.unet, streams=self.streams,
                ))
            reseed(101)
            self.memory = Static(c)
            for table in self.memory.tables:
                nn.init.normal_(table.weight, std=0.02)
            reseed(213)
            self.bank = SharedSemBank(c, self.sem_mode)
            reseed(214)
            self.semantic.update({str(i): Semantic(c, self.sem_mode) for i in c.readers})
            self.fast = FastWeight(c) if self.variant == "D4" else None
            reseed(317)
            self.pointer = CopyDoc(c)
            reseed(911)
            route = ValueRoute if self.unet else DepthRoute
            self.depth.update({str(i): route(c) for i in range(1, c.layers)})
            reseed(1411)
            self.mtp = MTP(c)
        phase = torch.arange(c.context, dtype=torch.float32)[:, None] * c.theta ** (
            -torch.arange(0, c.head, 2, dtype=torch.float32) / c.head
        )
        self.register_buffer("rope", torch.stack((phase.cos(), phase.sin())), persistent=False)

        self.cache_dtype = torch.float32

    @property
    def cache_dtype(self):
        return self._cache_dtype

    @cache_dtype.setter
    def cache_dtype(self, dtype):
        """Select storage before constructing any caches. No additional KV copy is retained."""
        self._cache_dtype = dtype
        for part in self.modules():
            part._rounded_kv = dtype == torch.bfloat16

    def make_cache(self, draft=False):
        from v10_cache import Cache, DraftCache

        return DraftCache(self) if draft else Cache(self)

    def features(
        self, ids, cache=None, isolated=None, stable_decode=False, addresses_only=False, prepared=None
    ):
        if ids.ndim != 2 or not 0 < ids.size(1) <= self.c.context:
            raise ValueError("empty input or context overflow")
        if cache is not None:
            if (
                cache.model is not self
                or cache.kv.dtype != self.cache_dtype
                or self.training
                or torch.is_grad_enabled()
                or ids.size(0) != 1
                or torch.is_autocast_enabled(ids.device.type)
                or prepared is not None
            ):
                raise ValueError("cache requires batch-one inference and its own mask")
            cache.make_room(ids)
        rel, allowed = prepared if prepared is not None else masks(ids, cache, isolated)
        rope = tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())
        x = self.emb(ids)
        info = {"semantic": {}, "depth": {}, "pointer": None, "address_replays": 0}
        a, b = history_ids(ids, cache)
        mem = self.memory(a, b, ids)
        replay = None
        if (
            not self.training
            and (stable_decode or cache is not None)
            and len(ids) == 1
            and ids.size(1) < self.c.context
            and not addresses_only
            and not torch.compiler.is_compiling()
        ):
            replay = PrefixRouting(self, ids, cache)
        value0 = checkpoints = None
        x = seed_streams(x, self.streams)
        previous = None
        early = []
        for i, block in enumerate(self.layers):
            if self.unet and i >= self.c.layers // 2:
                # The encoder and decoder see exactly the same token chunk.
                # No skip tensor or value0 ever crosses a decode transaction.
                j = self.c.layers - 1 - i
                x = x + self.skip_gates[j].view(1, 1, self.streams, 1) * early[j]
            h = read_streams(x)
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
                dynamic = self.fast if i == self.c.readers[-1] else None
                h = self.semantic[str(i)](
                    h, detail, self.bank, replay, str(i), dynamic, ids, cache
                )
                info["semantic"][str(i)] = detail
                if addresses_only and i == self.c.readers[-1]:
                    return None, info
            # The same correction goes to every stream. No data are carried
            # between time positions by DepthRoute, Engram reads or HC.
            x = x + (h - before).unsqueeze(-2)
            x, value0, previous = block(x, rope, allowed, cache, i, value0, route, rel, previous)
            if self.unet and i < self.c.layers // 2:
                early.append(x)
        info["address_replays"] = int(replay is not None and replay.addresses is not None)
        if cache is not None:
            cache.save_streams(x)
        h = self.final(SinglePassHC.mix(x, previous) if self.streams == 4 else read_streams(x))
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
        return (self.mtp(h, x, self, prepared=prepared),)

    def objective(self, x, y, isolated=None, prepared=None):
        if prepared is None:
            prepared = masks(x, None, isolated, self.pack_documents if self.training else None)
        h, info = self.features(x, isolated=isolated, prepared=prepared)
        z = self.c.z_loss if self.training else 0.0
        weight = self.emb.weight[:V]
        y = y.masked_fill(y == BOS, -100)
        mix, base, penalty = likelihood(h, weight, y, info["pointer"], self.c.chunk_tokens, z_loss=z)
        n = (y >= 0).sum().clamp_min(1)
        draft = chunked_loss_ce(
            self.drafts(h, x, prepared)[0],
            weight,
            draft_targets(y, prepared[0], 1),
            self.c.chunk_tokens,
            z_loss=z,
        )
        main, anchor = (mix + penalty).sum() / n, base.sum() / n
        info["draft_losses"] = draft.detach().reshape(1)
        info["loss_parts"] = torch.stack((main, anchor, draft)).detach()
        return main + self.anchor * anchor + self.c.mtp_weight * draft, info

    @torch.no_grad()
    def after_optimizer_step(self, info, valid):
        slots = {key: row["slots"] for key, row in info["semantic"].items()}
        commit_readers(self.semantic, slots, valid, True)
