"""The six paired 60M-class Kora v2 arena contenders (zero-based layer indices)."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import torch
from torch import nn
import torch.nn.functional as F

from v6_core import (BOS, C, V, Block, Cache, CopyDoc, DepthRoute, DraftCache, FlexDocuments,
                     Linear, MTP, PrefixRouting, Static, chunked_loss_ce, commit_readers,
                     full_probs, history_ids, likelihood, linear, masks, norm, tile_attention)
from v6_delta import SignedDeltaMemory, FF_COMPENSATION
from v6_semantic import MODES, SharedSemBank, Semantic

from v6_contract import NAMES, select_models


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


def twist(x):
    """Fixed orthogonal involution at the seam. The two orientations exchange halves."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat((b, a), -1)


class ReverseReader(nn.Module):
    """An independent query and a rank-16 residual adapter. No K/V projection or cache."""
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.orientation = nn.Parameter(torch.ones(c.d))
        self.bridge_logit = nn.Parameter(torch.full((c.d,), -2.))
        self.pre, self.post, self.qn = norm(c.d), norm(c.d), norm(c.head)
        self.q = Linear(c.d, c.d, bias=False)
        self.lora_a = Linear(c.d, 16, bias=False)
        self.lora_b = Linear(16, c.d, bias=False)
        nn.init.normal_(self.lora_b.weight, std=.005)

    def forward(self, x, paired, kv, block, rope, allowed):
        k, v = kv
        h = x + self.bridge_logit.sigmoid() * (twist(paired) - x)
        query = self.q(self.pre(h) * self.orientation)
        q = self.qn(query.unflatten(-1, (self.c.heads, self.c.head))).to(v.dtype)
        q = block.rotate(q, rope).transpose(1, 2)
        if isinstance(allowed, FlexDocuments):
            a = allowed.attend(q, k, v)
        else:
            a = tile_attention(q, k, v, is_causal=allowed is None,
                               attn_mask=None if allowed is None else allowed[:, None])
        z = h + block.out(a.transpose(1, 2).flatten(2))
        u = self.post(z)
        gate, value = block.up(u).chunk(2, -1)
        return z + block.down(F.silu(gate) * value) + self.lora_b(self.lora_a(u))


class Model(nn.Module):
    def __init__(self, name, c=Config(), sem_mode=None):
        super().__init__()
        self.name, = select_models([name])
        self.c = c
        self.variant = NAMES.index(self.name)
        if self.variant in (2, 3, 4) and c.ff <= FF_COMPENSATION:
            raise ValueError('FFN too narrow for iso-parameter compensation')
        self.folded = self.variant == 5
        self.sem_mode = sem_mode or ("xor" if self.variant in (1, 4, 5) else "base")
        if self.sem_mode not in MODES:
            raise ValueError("bad semantic ablation")
        self.sequence = tuple(range(6)) + tuple(reversed(range(6))) if self.folded else tuple(range(12))
        self.delta_layer = 6 if self.folded else 7
        self.use_muon = self.use_shared = True
        self.anchor = c.base_anchor
        self.pack_documents = None
        self.cache_dtype = torch.float32
        self.emb = nn.Embedding(V + 1, c.d)
        nn.init.normal_(self.emb.weight, std=.02)
        self.layers, self.reverse = nn.ModuleList(), nn.ModuleList()
        self.final = norm(c.d)
        self.delta = None
        seed = torch.initial_seed()
        # Branch-local initialization keeps every unaffected matrix paired, even
        # after a width change. It also leaves the same dropout RNG stream.
        with torch.random.fork_rng(devices=[]):
            def reseed(offset):
                torch.random.default_generator.manual_seed((seed + offset) % 2**63)
            for i in range(6 if self.folded else 12):
                reseed(2000 + i)
                shrink = self.variant in (2, 3, 4) and i == 7
                self.layers.append(Block(replace(c, ff=c.ff-FF_COMPENSATION) if shrink else c))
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
            if self.folded:
                for i in range(6, 12):
                    # Only the face writes values. Reverse queries use the exact same K,V.
                    self.depth[str(i)].register_parameter("value_logits", None)
                reseed(1317)
                self.reverse.extend(ReverseReader(c) for _ in range(6))
            reseed(1411)
            self.mtp = MTP(c)
            if self.variant >= 2:
                reseed(1511)
                self.delta = SignedDeltaMemory(c.d, signed=self.variant != 2)
        phase = torch.arange(c.context, dtype=torch.float32)[:, None] * c.theta**(
            -torch.arange(0, c.head, 2, dtype=torch.float32) / c.head)
        self.register_buffer("rope", torch.stack((phase.cos(), phase.sin())), persistent=False)

    def make_cache(self, draft=False):
        return DraftCache(self) if draft else Cache(self)

    def features(self, ids, cache=None, isolated=None, stable_decode=False,
                 addresses_only=False, prepared=None, state=None):
        if ids.ndim != 2 or not 0 < ids.size(1) <= self.c.context:
            raise ValueError("empty input or context overflow")
        if state is not None and (cache is not None or self.delta is None):
            raise ValueError("state needs a recurrent model without an existing cache")
        if cache is not None:
            if (cache.model is not self or self.training or torch.is_grad_enabled()
                    or ids.size(0) != 1 or torch.is_autocast_enabled(ids.device.type)):
                raise ValueError("cache requires batch-one FP32 inference")
            cache.make_room(ids)
            state = cache.state
        a, b = history_ids(ids, cache)
        rel, allowed = prepared if prepared is not None else masks(ids, cache, isolated)
        rope = tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())
        x = self.emb(ids)
        mem = self.memory(a, b, ids)
        info = {"semantic": {}, "depth": {}, "state": None}
        replay = None
        if (not self.training and (stable_decode or cache is not None) and len(ids) == 1
                and ids.size(1) < self.c.context and not addresses_only):
            replay = PrefixRouting(self, ids, cache, state)
        value0 = checkpoints = None
        faces, face_kv = [], []
        for i, index in enumerate(self.sequence):
            block = self.layers[index]
            back = self.folded and i >= 6
            if self.folded and i == 6:
                x = twist(x)
            if self.delta is not None and i == self.delta_layer:
                save_first = cache is not None and (cache.serial or cache.transaction)
                x, end, first, stats = self.delta(x, ids == BOS, state, save_first=save_first)
                if cache is not None:
                    cache.state = first if cache.serial else end
                    cache.first_state = first if cache.transaction else None
                info["state"], info["delta_stats"] = end, stats
            if i % self.c.depth_stride == 0:
                anchor = F.rms_norm(x.float(), (self.c.d,), eps=1e-5).unsqueeze(-2)
                checkpoints = anchor if i == 0 else torch.cat((checkpoints, anchor), -2)
            route = None
            if i:
                route = self.depth[str(i)]
                x, info["depth"][str(i)] = route(x, checkpoints)
            if i in self.c.static_layers:
                x = self.memory.inject(x, mem, self.c.static_layers.index(i))
            if str(i) in self.semantic:
                detail = {}
                x = self.semantic[str(i)](x, detail, self.bank, replay, str(i))
                info["semantic"][str(i)] = detail
                if addresses_only and i == self.c.readers[-1]:
                    return None, info
            if back:
                x = self.reverse[i - 6](x, faces[index], face_kv[index], block, rope, allowed)
            else:
                x, value0 = block(x, rope, allowed, cache, index, value0, route,
                                  face_kv if self.folded else None)
                if self.folded:
                    faces.append(x)
        info["address_replays"] = int(replay is not None and replay.addresses is not None)
        h = self.final(x)
        info["pointer"] = self.pointer(h, ids, a, b, allowed, cache)
        if cache is not None:
            cache.pos += 1 if cache.serial else ids.size(1)
        return h, info

    def head(self, h):
        return linear(h, self.emb.weight[:V])

    def forward(self, x, labels=None, *, cache=None, isolated=None, state=None, prepared=None):
        if labels is not None:
            if cache is not None:
                raise ValueError("training cannot mutate the decode cache")
            return self.objective(x, labels, isolated, state, prepared)
        h, info = self.features(x, cache, isolated, stable_decode=not self.training, state=state)
        prob = full_probs(self.head(h), info["pointer"])
        return prob.clamp_min(torch.finfo(torch.float32).tiny).log(), info

    def nll(self, x, y, isolated=None, state=None):
        h, info = self.features(x, isolated=isolated, state=state)
        mix, base = likelihood(h, self.emb.weight[:V], y, info["pointer"], self.c.chunk_tokens)
        return mix, base, info

    def objective(self, x, y, isolated=None, state=None, prepared=None):
        if prepared is None:
            prepared = masks(x, None, isolated, self.pack_documents if self.training else None)
        h, info = self.features(x, isolated=isolated, prepared=prepared, state=state)
        z = self.c.z_loss if self.training else 0.
        weight = self.emb.weight[:V]
        mix, base, penalty = likelihood(h, weight, y, info["pointer"], self.c.chunk_tokens, z_loss=z)
        n = (y >= 0).sum().clamp_min(1)
        draft_h = self.mtp(h, x, self, isolated, prepared)
        targets = y.masked_fill(x == BOS, -100)
        targets[:, 0] = -100
        draft = chunked_loss_ce(draft_h, weight, targets, self.c.chunk_tokens, z_loss=z)
        main, anchor = (mix + penalty).sum() / n, base.sum() / n
        info["loss_parts"] = torch.stack((main, anchor, draft)).detach()
        return main + self.anchor * anchor + self.c.mtp_weight * draft, info

    @torch.no_grad()
    def after_optimizer_step(self, info, valid):
        slots = {key: row["slots"] for key, row in info["semantic"].items()}
        commit_readers(self.semantic, slots, valid, True)

