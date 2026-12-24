"""Step 17. M1 control, partial RoPE, online state, SWA and no-draft arms."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from v11_contract import WINDOW, LOCAL_LAYERS, DENSE_WIDTHS, ROUTED_WIDTHS, SITES, select_models, widths
from v11_contract import NAMES as NAMES
from v11_core import (
    BOS,
    MTP,
    C,
    CopyDoc,
    DepthRoute,
    PrefixRouting,
    Static,
    V,
    chunked_loss_ce,
    commit_readers,
    full_probs,
    history_ids,
    sliding_mask,
    likelihood,
    linear,
    masks,
    norm,
)
from v11_frontier import FrontierBlock, read_streams, seed_streams
from v11_semantic import Semantic, SharedSemBank
from v11_fast import FastWeight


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


def join_rows(outputs):
    """Combine independent reference rows. Counters aggregate, hidden states concatenate."""

    def combine(values, key=None):
        value = values[0]
        if isinstance(value, dict):
            return {k: combine([v[k] for v in values], k) for k in value}
        if key in ("counts", "work", "address_replays"):
            return sum(values)
        if key == "overflow":
            return torch.stack(values).any()
        if value is None or value.ndim == 0:
            return value
        return torch.cat(values, 0)

    return combine([r[0] for r in outputs]), combine([r[1] for r in outputs])


class Model(nn.Module):
    def __init__(self, name, c=Config()):
        super().__init__()
        (self.name,) = select_models([name])
        self.c = c
        self.canon = self.mhc = self.gated = self.relu2 = True
        self.vanilla = self.unet = False
        self.streams = 2
        self.routed_width = round(ROUTED_WIDTHS[self.name] * c.ff / 1536)
        self.sites = SITES if self.routed_width else ()
        self.variant = self.name[:2]
        self.partial = self.balanced = self.normuon = self.cwd = self.variant != "E0"
        self.local_layers = LOCAL_LAYERS if self.variant == "E3" else ()
        self.window = WINDOW if self.local_layers else None
        self.k = int(self.variant != "E4")
        self.sem_mode = "xor"
        self.use_muon = self.use_shared = True
        self.anchor = c.base_anchor
        self.pack_documents = None
        self.emb = nn.Embedding(V + 1, c.d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList()
        self.final = norm(c.d)
        seed = torch.initial_seed()
        # Smaller configurations are used by the CPU compiler and driver fixtures only.
        schedule = widths(self.name)
        with torch.random.fork_rng(devices=[]):

            def reseed(offset):
                torch.random.default_generator.manual_seed((seed + offset) % 2**63)

            for i in range(c.layers):
                reseed(2000 + i)
                base = round(DENSE_WIDTHS[i] * c.ff / 1536)
                shared = round(schedule[i] * c.ff / 1536)
                self.layers.append(
                    FrontierBlock(
                        c, base, shared, self.routed_width if i in self.sites else 0,
                        partial=self.partial,
                        folded=(3 * c.sem_heads + (i == 10)) // 2
                        if self.variant == "E2" and i in (10, 11) else 0,
                    )
                )
            reseed(101)
            self.memory = Static(c)
            for table in self.memory.tables:
                nn.init.normal_(table.weight, std=0.02)
            reseed(213)
            self.bank = SharedSemBank(c, self.sem_mode)
            reseed(214)
            self.semantic = nn.ModuleDict({str(i): Semantic(c, self.sem_mode) for i in c.readers})
            self.fast = FastWeight(c) if self.variant == "E2" else None
            reseed(317)
            self.pointer = CopyDoc(c)
            reseed(911)
            self.depth = nn.ModuleDict({str(i): DepthRoute(c) for i in range(1, c.layers)})
            reseed(1411)
            self.mtp = MTP(c) if self.k else None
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
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("supported cache storage is FP32 or BF16")
        self._cache_dtype = dtype
        for part in self.modules():
            part._rounded_kv = dtype == torch.bfloat16
            # The extra eight discrete selections in sparse arms make even
            # FP32 cache tests sensitive to one-ULP changes at a memory cutoff.
            part._stable_cpu = bool(self.sites) or dtype == torch.bfloat16

    def configure_dispatch(self, path, capacity=None, *, verified=None):
        if path not in ("padded", "tiled", "exact", "grouped", "all", "cpu_grouped"):
            raise ValueError("unsupported dispatch")
        if path == "grouped" and not (
            self.emb.weight.is_cuda
            and verified
            and verified.get("native")
            and verified.get("device") == "cuda"
            and verified.get("width") == self.routed_width
            and verified.get("cases")
        ):
            raise ValueError("grouped_mm requires a CUDA preflight on this expert shape")
        if path == "cpu_grouped" and (self.emb.weight.device.type != "cpu"
                                      or not callable(getattr(F, "grouped_mm", None))):
            raise ValueError("PyTorch CPU grouped_mm is unavailable")
        if path == "all" and self.emb.weight.is_cuda:
            raise ValueError("all-expert census is CPU-only")
        for i in self.sites:
            self.layers[i].experts.path = path
            self.layers[i].experts.capacity = capacity

    def make_cache(self, draft=False):
        from v11_cache import Cache, DraftCache

        if draft and not self.k:
            raise ValueError("this arm has no draft")
        return DraftCache(self) if draft else Cache(self)

    def features(
        self,
        ids,
        cache=None,
        isolated=None,
        stable_decode=False,
        addresses_only=False,
        prepared=None,
        *,
        trial=False,
        draws=None,
    ):
        if ids.ndim != 2 or not 0 < ids.size(1) <= self.c.context:
            raise ValueError("empty input or context overflow")
        # In CPU reference mode use the same BLAS shapes for a sequence in
        # any row. This avoids hardware-dependent reductions changing hard
        # addresses. The actual batched training and CUDA paths are untouched.
        if (
            len(ids) > 1
            and not self.training
            and not torch.is_grad_enabled()
            and ids.device.type == "cpu"
            and cache is None
            and not torch.compiler.is_compiling()
        ):
            outputs = []
            for row in range(len(ids)):
                sliced = None
                if prepared is not None:
                    rel, allowed = prepared
                    sliced = (
                        rel[row : row + 1],
                        None if allowed is None else allowed[row : row + 1],
                    )
                outputs.append(
                    self.features(
                        ids[row : row + 1], None, isolated, stable_decode, addresses_only, sliced
                    )
                )
            return join_rows(outputs)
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
        a, b = history_ids(ids, cache)
        rel, allowed = prepared if prepared is not None else masks(ids, cache, isolated)
        local = sliding_mask(allowed, ids, cache, self.window) if self.local_layers else None
        rope = tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())
        x = self.emb(ids)
        mem = self.memory(a, b, ids, None if draws is None else draws[0])
        info = {"semantic": {}, "depth": {}, "moe": {}}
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
        for i, block in enumerate(self.layers):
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
                h = self.semantic[str(i)](h, detail, self.bank, replay, str(i), dynamic, ids, cache)
                info["semantic"][str(i)] = detail
                if addresses_only and i == self.c.readers[-1]:
                    return None, info
            # The same correction goes to every stream. No data are carried
            # between time positions by DepthRoute, Engram reads or HC.
            x = x + (h - before).unsqueeze(-2)
            block_mask = local if i in self.local_layers else allowed
            x, value0, details = block(x, rope, block_mask, cache, i, value0, route, rel, trial=trial)
            if details is not None:
                info["moe"][str(i)] = details
        info["address_replays"] = int(replay is not None and replay.addresses is not None)
        if cache is not None:
            cache.save_streams(x)
        h = self.final(read_streams(x))
        info["pointer"] = self.pointer(
            h, ids, a, b, allowed, cache, None if draws is None else draws[1]
        )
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
        h, info = self.features(
            x, cache, isolated, stable_decode=not self.training, prepared=prepared
        )
        prob = full_probs(self.head(h), info["pointer"])
        return prob.clamp_min(torch.finfo(torch.float32).tiny).log(), info

    def nll(self, x, y, isolated=None):
        h, info = self.features(x, isolated=isolated)
        mix, base = likelihood(h, self.emb.weight[:V], y, info["pointer"], self.c.chunk_tokens)
        return mix, base, info

    def drafts(self, h, x, prepared):
        if not self.k:
            return ()
        if (
            len(x) > 1
            and not self.training
            and not torch.is_grad_enabled()
            and x.device.type == "cpu"
            and not torch.compiler.is_compiling()
        ):
            rel, allowed = prepared
            return (
                torch.cat(
                    [
                        self.mtp(
                            h[i : i + 1],
                            x[i : i + 1],
                            self,
                            prepared=(
                                rel[i : i + 1],
                                None if allowed is None else allowed[i : i + 1],
                            ),
                        )
                        for i in range(len(x))
                    ]
                ),
            )
        return (self.mtp(h, x, self, prepared=prepared),)

    def objective(self, x, y, isolated=None, prepared=None, *, trial=False, draws=None):
        if prepared is None:
            prepared = masks(x, None, isolated, self.pack_documents if self.training else None)
        h, info = self.features(x, isolated=isolated, prepared=prepared, trial=trial, draws=draws)
        z = self.c.z_loss if self.training else 0.0
        weight = self.emb.weight[:V]
        y = y.masked_fill(y == BOS, -100)
        mix, base, penalty = likelihood(
            h, weight, y, info["pointer"], self.c.chunk_tokens, z_loss=z
        )
        n = (y >= 0).sum().clamp_min(1)
        if not self.k:
            main, anchor = (mix + penalty).sum() / n, base.sum() / n
            info["draft_losses"] = main.new_empty(0)
            info["loss_parts"] = torch.stack((main, anchor)).detach()
            return main + self.anchor * anchor, info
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
        for i in self.sites:
            self.layers[i].experts.after_step(info["moe"][str(i)]["ids"], valid)

    @torch.no_grad()
    def commit_counts(self, slots, valid, rows):
        if not self.training:
            return
        commit_readers(self.semantic, slots, valid, True)
        for j, i in enumerate(self.sites):
            experts = self.layers[i].experts
            experts.commit(rows[j, : len(experts.bias)])
