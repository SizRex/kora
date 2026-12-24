"""Kora v2.5 Unified Dream Portfolio: Composable G1-G5, C1, H1-H5, and N1-N5 Arms.

Every architectural arm and stack preserves exact zero delta in stored parameters
(103,823,888), active parameters (56,637,968), matrix FLOPs/token (119,826,562),
and main/CopyDoc KV-cache bytes relative to F0_KoraV2_Freeze (E4_MoE_NoMTP),
with strict 0.0 causal and cross-BOS isolation.
"""

from __future__ import annotations

import math
import types
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

import v11_cache
import v11_core
import v11_dispatch
import v11_frontier
import v11_models
import v11_moe
import v11_semantic

SEED = 4829

ALL_FLAGS = (
    "g1",  # FineMoE 18x384 top-3 (L9 shared -24)
    "g2",  # BOS-safe NoPE KeyShift (+48 theta, L11 post FoldedNorm(48))
    "g3",  # DepthBackout (+4 scalars, L10 post FoldedNorm(4))
    "g4",  # LateSemReader (readers=(6, 9, 11))
    "c1",  # CanonFast (canon weights mult=10, wd=0)
    "h1",  # CleanSinkhorn (active-grad mask, beta=0.90, gamma_vocab=0.75, CWD 0.03)
    "h2",  # TriMemNorMuon (11 tri-memory & pointer 2D matrices into NorMuon+CWD)
    "h3",  # RegAnneal (cooldown annealing Static.dropout, pointer_dropout, base_anchor)
    "h4",  # ZeroFloorTailEMA (terminal LR floor 0.005 + FP32 TailEMA + 5% bias freeze)
    "h5",  # ControlWake (DepthRoute/Semantic init + control group mult=8, wd=0)
    "n1",  # CrossBus (Dual-Bus Q/K/V, Shared/Routed/Router, Tri-Memory; L8 -20, L0 FoldedNorm(55))
    "n2",  # SkipHashEngram (8x 65536x16 multi-hash + skip-bigram (a, z))
    "n3",  # OddsRoute (Contrastive global-odds MoE routing; L1 FoldedNorm(8))
    "n4",  # DualCopyDoc (2x32 specialist CopyDoc + adaptive recency + sharpness; L9 -2, L10 FoldedNorm(15))
    "n5",  # SemModMOLS (Match-aware rank-64 bilinear SemBank + GF(64) MOLS-2; L2-L7 -24, L8 -6, L1 FoldedNorm(48))
)
FLAG_SET = frozenset(ALL_FLAGS)

ARM_SPECS: dict[str, tuple[str, ...]] = {
    "F0_KoraV2_Freeze": (),
    # Track G (Probe-backed architecture)
    "G1_FineMoE18x384": ("g1",),
    "G2_NoPEKeyShift": ("g2",),
    "G3_DepthBackout": ("g3",),
    "G4_LateSemReader": ("g4",),
    "G5_Stack": ("g1", "g2", "g3", "g4"),
    "C1_CanonFast": ("c1",),
    # Track H (Zero-inference-cost optimizer, schedule & dynamics)
    "H1_CleanSinkhorn": ("h1",),
    "H2_TriMemNorMuon": ("h2",),
    "H3_RegAnneal": ("h3",),
    "H4_ZeroFloorTailEMA": ("h4",),
    "H5_ControlWake": ("h5",),
    "H_Stack": ("h1", "h2", "h3", "h4", "h5"),
    # Track N (Original Kora-native architecture)
    "N1_CrossBus": ("n1",),
    "N2_SkipHashEngram": ("n2",),
    "N3_OddsRoute": ("n3",),
    "N4_DualCopyDoc": ("n4",),
    "N5_SemModMOLS": ("n5",),
    "N_Stack": ("n1", "n2", "n3", "n4", "n5"),
    # High-synergy pairs & grand stacks
    "G1_N3_FineOddsMoE": ("g1", "n3"),
    "G4_N5_LateSemMOLS": ("g4", "n5"),
    "G5_H_Stack": ("g1", "g2", "g3", "g4", "c1", "h1", "h2", "h3", "h4", "h5"),
    "GN_GrandStack": ("g1", "g2", "g3", "g4", "n1", "n2", "n3", "n4", "n5"),
    "GHN_DreamStack": (
        "g1", "g2", "g3", "g4", "c1",
        "h1", "h2", "h3", "h4", "h5",
        "n1", "n2", "n3", "n4", "n5",
    ),
}

ALIASES: dict[str, str] = {
    "F0": "F0_KoraV2_Freeze",
    "G1": "G1_FineMoE18x384",
    "G2": "G2_NoPEKeyShift",
    "G3": "G3_DepthBackout",
    "G4": "G4_LateSemReader",
    "G5": "G5_Stack",
    "C1": "C1_CanonFast",
    "H1": "H1_CleanSinkhorn",
    "H2": "H2_TriMemNorMuon",
    "H3": "H3_RegAnneal",
    "H4": "H4_ZeroFloorTailEMA",
    "H5": "H5_ControlWake",
    "H": "H_Stack",
    "N1": "N1_CrossBus",
    "N2": "N2_SkipHashEngram",
    "N3": "N3_OddsRoute",
    "N4": "N4_DualCopyDoc",
    "N5": "N5_SemModMOLS",
    "N": "N_Stack",
    "G1_N3": "G1_N3_FineOddsMoE",
    "G4_N5": "G4_N5_LateSemMOLS",
    "G5_H": "G5_H_Stack",
    "GN": "GN_GrandStack",
    "GHN": "GHN_DreamStack",
}
ALIASES.update({name: name for name in ARM_SPECS})

# Fixed NoPE mask matching FrontierBlock.rotate (rotates 0..15 & 32..47; NoPE is 16..31 & 48..63)
_NOPE_CPU = torch.zeros(64, dtype=torch.float32)
_NOPE_CPU[16:32] = 1.0
_NOPE_CPU[48:64] = 1.0

# Distinct all-prime hash tuples for N2_SkipHashEngram (all intermediates < 2^62)
_HASH_SPEC_0 = (
    (7639, 1000003, 2000000011, 0),
    (29717, 1000033, 2000000033, 1),
    (53411, 1000037, 2000000063, 2),
    (79193, 1000039, 2000000087, 3),  # skip-bigram (a, z)
)
_HASH_SPEC_1 = (
    (9157, 1000003, 2000000089, 0),
    (41611, 1000033, 2000000099, 1),
    (67801, 1000037, 2000000137, 2),
    (95203, 1000081, 2000000141, 3),  # skip-bigram (a, z)
)

# softplus(0.541324854612918) == 1.0 exactly (ln(e - 1))
_INV_SOFTPLUS_1 = math.log(math.e - 1.0)
# softplus(-1.2586915494) == 0.25000000 exactly (ln(e^0.25 - 1))
_INV_SOFTPLUS_025 = math.log(math.expm1(0.25))


def resolve_arm(token: str) -> tuple[str, frozenset[str]]:
    """Resolve a named arm, short alias, or dynamic CUSTOM:f1+f2+... specification."""
    if token in ALIASES:
        canon = ALIASES[token]
        return canon, frozenset(ARM_SPECS[canon])
    if token.upper().startswith("CUSTOM:"):
        raw = token.split(":", 1)[1].strip()
        parts = [p.strip().lower() for p in raw.replace(",", "+").split("+") if p.strip()]
        if not parts:
            raise ValueError(f"empty CUSTOM arm spec: {token!r}")
        unknown = [p for p in parts if p not in FLAG_SET]
        if unknown:
            raise ValueError(f"unknown flags in {token!r}: {unknown}")
        ordered = tuple(f for f in ALL_FLAGS if f in parts)
        canon = "CUSTOM_" + "_".join(f.upper() for f in ordered)
        return canon, frozenset(ordered)
    raise ValueError(f"unknown Kora v2.5 arm token: {token!r}")


def _linear_slice(module: nn.Module, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Slice projection matching v11_core.Linear CPU eval padding rules."""
    if (
        not module.training
        and not torch.is_grad_enabled()
        and x.device.type == "cpu"
        and x.ndim == 3
        and x.size(0) == 1
        and x.size(1) < 16
    ):
        rows = x.size(1)
        tile = F.pad(x, (0, 0, 0, 16 - rows))
        return F.linear(tile, weight)[:, :rows]
    return F.linear(x, weight)


def _padded_rows_k(rows, which, rank, counts, up, down, cap, k, *, trial=False):
    """Top-k generic version of v11_dispatch.padded_rows."""
    experts, dim = len(up), rows.size(-1)
    if cap < 1:
        raise ValueError("positive expert capacity required")
    overflow = counts.max() > cap
    if not trial and cap < len(rows) // k and bool(overflow):
        return v11_dispatch.exact_rows(rows, counts, up, down), overflow, counts.sum()
    if trial and experts * cap < len(rows):
        raise ValueError("the trial workspace must fit at least the mean load")
    slot = which * cap + rank
    if trial and cap < len(rows) // k:
        slot = torch.where(overflow, torch.arange(len(rows), device=rows.device), slot)
        rows = torch.where(overflow, 0.0, rows)
    workspace = rows.new_zeros(experts * cap, dim).index_copy(0, slot, rows)
    u = torch.bmm(workspace.view(experts, cap, dim), up.mT)
    y = torch.bmm(F.relu(u).square(), down.mT)
    return y.flatten(0, 1).index_select(0, slot), overflow, counts.new_tensor(experts * cap)


def dispatch_k(x, ids, up, down, path, *, capacity=None, trial=False, kernel=None, reference=False):
    """Dropless expert dispatch supporting arbitrary E (12/18) and top-k (2/3)."""
    counts, order, which, rank = v11_dispatch.layout(ids, len(up))
    k = ids.size(-1)
    rows = x.index_select(0, order // k)
    overflow = counts.new_zeros((), dtype=torch.bool)
    if path == "exact":
        out = v11_dispatch.exact_rows(rows, counts, up, down, reference=reference)
        work = counts.sum()
    elif path == "padded":
        cap = len(x) if capacity is None else capacity
        out, overflow, work = _padded_rows_k(rows, which, rank, counts, up, down, cap, k, trial=trial)
    elif path == "tiled":
        out, work = v11_dispatch.tiled_rows(rows, which, rank, counts, up, down)
    elif path == "cpu_grouped":
        if x.device.type != "cpu" or kernel is not None:
            raise RuntimeError("CPU audit requires the public CPU operator")
        if torch.is_autocast_enabled("cpu"):
            rows, up, down = rows.bfloat16(), up.bfloat16(), down.bfloat16()
        out, work = v11_dispatch.grouped_rows(rows, which, rank, counts, up, down, kernel=F.grouped_mm)
    elif path == "grouped":
        if kernel is None:
            rows, up, down = rows.bfloat16(), up.bfloat16(), down.bfloat16()
        out, work = v11_dispatch.grouped_rows(rows, which, rank, counts, up, down, kernel=kernel)
    else:
        raise ValueError(f"unknown dispatch {path!r}")
    return v11_dispatch.restore(out, order, k), counts, overflow, work


def selection_v25(x, router, bias, k, *, odds_theta=None, reference=False):
    """FP32 top-k routing with deterministic ties and optional N3 global-odds scaling."""
    with torch.autocast(x.device.type, enabled=False):
        if reference:
            rows = F.pad(x.float(), (0, 0, 0, (-len(x)) % 16)).view(-1, 16, x.size(-1))
            logits = torch.bmm(rows, router.float().T.expand(len(rows), -1, -1)).reshape(
                -1, len(bias)
            )[: len(x)]
        else:
            logits = F.linear(x.float(), router.float())
        e = logits.size(-1)
        adjusted = logits.detach() + bias
        picks = []
        rest = adjusted
        for _ in range(k):
            j = rest.argmax(-1, keepdim=True)
            picks.append(j)
            rest = rest.scatter(-1, j, -torch.inf)
        ids = torch.cat(picks, -1)
        margin = adjusted.gather(-1, picks[-1]).squeeze(-1) - rest.amax(-1)
        top_logits = logits.gather(-1, ids)
        prob = top_logits.softmax(-1)
        if odds_theta is not None:
            # Finite -1e9 mask (exp(-1e9) == 0.0 in FP32) guarantees NaN-free autograd.
            sel_mask = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, ids, True)
            lse_top = top_logits.logsumexp(-1)
            lse_rest = logits.masked_fill(sel_mask, -1e9).logsumexp(-1)
            u = lse_top - lse_rest - math.log(k / (e - k))
            alpha = F.softplus(odds_theta.float()).clamp_max(2.0)
            scale = 2.0 * torch.sigmoid(alpha * u)
            prob = prob * scale.unsqueeze(-1)
        return ids, prob, margin


class V25RoutedExperts(nn.Module):
    """Unified routed ReLU^2 MoE supporting G1 (18x384 top-3), N3 (OddsRoute), and N1 (router_in)."""

    def __init__(self, d, width, std, *, experts=12, top_k=2, odds=False):
        super().__init__()
        self.num_experts = experts
        self.top_k = top_k
        self.up = nn.Parameter(torch.empty(experts, width, d))
        self.down = nn.Parameter(torch.empty(experts, d, width))
        nn.init.uniform_(self.up, -1.0 / math.sqrt(d), 1.0 / math.sqrt(d))
        nn.init.normal_(self.down, std=std)
        self.router = nn.Linear(d, experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.001)
        self.register_buffer("bias", torch.zeros(experts))
        self.register_buffer("ema", torch.zeros(experts))
        if odds:
            self.odds_theta = nn.Parameter(torch.tensor(_INV_SOFTPLUS_025, dtype=torch.float32))
        else:
            self.odds_theta = None
        self.path = "exact"
        self.capacity = None

    def forward(self, z, shared, *, router_in=None, trial=False):
        shape, d = z.shape[:-1], z.size(-1)
        x = z.reshape(-1, d)
        rx = x if router_in is None else router_in.reshape(-1, d)
        reference = (
            not self.training
            and not torch.is_grad_enabled()
            and not z.is_cuda
            and x.dtype == torch.float32
        )
        ids, prob, margin = selection_v25(
            rx, self.router.weight, self.bias, self.top_k, odds_theta=self.odds_theta, reference=reference
        )
        path, cap = self.path, self.capacity
        if path == "grouped" and not (z.is_cuda and torch.is_autocast_enabled("cuda")):
            path = "exact"
        if path == "padded" and not self.training and cap is not None:
            cap = None if not z.is_cuda else min(len(x), max(1, math.ceil(len(x) / 4)))
        values, counts, overflow, work = dispatch_k(
            x, ids, self.up, self.down, path, capacity=cap, trial=trial, reference=reference
        )
        routed = (float(self.top_k) * (prob.unsqueeze(-1) * values.float()).sum(1)).reshape(*shape, d)
        shared_f = shared.float()
        result = shared_f + routed
        with torch.no_grad():
            details = dict(
                ids=ids.view(*shape, self.top_k),
                probs=prob.detach().view(*shape, self.top_k),
                margin=margin.view(*shape),
                counts=counts,
                overflow=overflow,
                work=work,
                shared_ms=shared_f.detach().square().mean(-1),
                routed_ms=routed.detach().square().mean(-1),
            )
        return result, details

    @torch.no_grad()
    def commit(self, counts):
        if not self.training:
            return
        c = counts.float()
        denom = c.sum()
        r = (len(self.bias) * c / denom.clamp_min(1.0) - 1.0).clamp(-1.0, 4.0)
        ema = 0.85 * self.ema + 0.15 * r
        update = self.bias - 0.025 * torch.tanh(2.0 * ema)
        b = (update - update.mean()).clamp(-6.0, 6.0)
        self.ema.copy_(torch.where(denom > 0, ema, self.ema))
        self.bias.copy_(torch.where(denom > 0, b, self.bias))

    @torch.no_grad()
    def after_step(self, ids, valid):
        self.commit(v11_dispatch.histogram(ids, len(self.bias), valid))


def hash_ngram_seeded(x, modulus, salt, mult, mix):
    h = x[..., 0] ^ salt
    for j in range(1, x.shape[-1]):
        h = (h * mult + x[..., j] + 9176 * j) % 2147483647
    h = ((h ^ (h >> 16)) * mix) % 2147483647
    return (h ^ (h >> 13)) % modulus


class SkipHashStatic(nn.Module):
    """N2: Multi-hash 8x(65536x16) subspace + skip-bigram (a, z) Static Engram (exact param/FLOP parity)."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        if c.mem % 4:
            raise ValueError("c.mem must be divisible by 4 for SkipHashStatic")
        sub_dim = c.mem // 4
        self.tables = nn.ModuleList([
            nn.Embedding(4 * c.bi, sub_dim),
            nn.Embedding(4 * c.tri, sub_dim),
        ])
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.02)
        self.gates = nn.ModuleList(v11_core.Linear(c.d + 2 * c.mem, 1) for _ in c.static_layers)
        self.out = nn.ModuleList(v11_core.Linear(2 * c.mem, c.d, bias=False) for _ in c.static_layers)
        for g in self.gates:
            nn.init.constant_(g.bias, -2.0)
        self.register_buffer("drop_buf", torch.tensor(c.dropout, dtype=torch.float32), persistent=False)

    def forward(self, a, b, z, draw=None):
        bi_in = torch.stack((b, z), -1)
        skip_in = torch.stack((a, z), -1)
        tri_in = torch.stack((a, b, z), -1)
        idx0 = torch.stack(
            [
                hash_ngram_seeded(skip_in if slot == 3 else bi_in, self.c.bi, s, m, mx) + slot * self.c.bi
                for s, m, mx, slot in _HASH_SPEC_0
            ],
            dim=-1,
        )
        idx1 = torch.stack(
            [
                hash_ngram_seeded(skip_in if slot == 3 else tri_in, self.c.tri, s, m, mx) + slot * self.c.tri
                for s, m, mx, slot in _HASH_SPEC_1
            ],
            dim=-1,
        )
        mem = torch.cat(
            (self.tables[0](idx0).flatten(-2), self.tables[1](idx1).flatten(-2)),
            dim=-1,
        )
        if self.training and self.c.dropout:
            draw = torch.rand(len(z), 1, 1, device=z.device) if draw is None else draw
            mem = mem * (draw >= self.drop_buf)
        return mem

    def inject(self, h, mem, index):
        gate = v11_core.gate_sigmoid(self, self.gates[index](torch.cat((h, mem), -1)))
        return h + gate * self.out[index](mem)


class _HeadAlignCache:
    """Per-head Witness alignment cache proxy for N4_DualCopyDoc decode parity."""

    def __init__(self, cache, head_idx: int):
        self._cache = cache
        self._head_idx = head_idx

    @property
    def pos(self):
        return self._cache.pos

    @property
    def last_alignment(self):
        buf = getattr(self._cache, "_dual_align", None)
        return None if buf is None else buf[self._head_idx]

    def save_alignment(self, raw):
        if self._cache.pending is None:
            buf = getattr(self._cache, "_dual_align", None)
            if buf is None:
                buf = [None, None]
                self._cache._dual_align = buf
            buf[self._head_idx] = raw[:, -1:].clone()
        else:
            pbuf = self._cache.pending.setdefault("dual_align", [None, None])
            pbuf[self._head_idx] = raw


class DualCopyDoc(nn.Module):
    """N4: Dual-specialist (2x32) CopyDoc + adaptive log-distance recency + sharpness guard."""

    def __init__(self, c):
        super().__init__()
        self.guard = True
        self.heads = 2
        self.dv = 64
        d = c.d
        self.q = v11_core.Linear(d, 64, bias=False)
        self.k = v11_core.Linear(d, 64, bias=False)
        self.v = v11_core.Linear(d, self.dv, bias=False)
        self.qn_w = nn.Parameter(torch.ones(2, 32))
        self.kn_w = nn.Parameter(torch.ones(2, 32))
        self.log_scale = nn.Parameter(torch.zeros(2))
        self.beta1 = nn.Parameter(torch.tensor([1.5, 0.25]))
        self.beta2 = nn.Parameter(torch.tensor([2.0, 0.25]))
        w0 = v11_core.Witness()
        w1 = v11_core.Witness()
        with torch.no_grad():
            w1.credit.fill_(0.2)
            w1.trust.fill_(0.15)
        self.witness = nn.ModuleList([w0, w1])
        self.gate = v11_core.Linear(c.d + 65, 1)
        nn.init.normal_(self.gate.weight, std=0.01)
        nn.init.constant_(self.gate.bias, -2.0)
        self.confidence = nn.Parameter(torch.tensor(-0.35))
        self.head_ctrl = v11_core.Linear(d, 4, bias=True)
        nn.init.zeros_(self.head_ctrl.weight)
        nn.init.zeros_(self.head_ctrl.bias)
        self.w_sharp = nn.Parameter(torch.zeros(2))
        self.u_cmp = nn.Parameter(torch.zeros(3))
        self.self_bias_1 = nn.Parameter(torch.tensor(0.0))
        self.dropout = c.pointer_dropout
        self.register_buffer("drop_buf", torch.tensor(c.pointer_dropout, dtype=torch.float32), persistent=False)

    @staticmethod
    def _rms_head(x, w):
        return F.rms_norm(x.float(), (32,), eps=1e-5) * w.float()

    def forward(self, h, x, prev2, prev, allowed, cache, draw=None):
        z = h
        q = self._rms_head(self.q(z).float().unflatten(-1, (2, 32)), self.qn_w)
        key = self._rms_head(self.k(z).float().unflatten(-1, (2, 32)), self.kn_w)
        v = self.v(z)
        key_flat = key.flatten(-2)  # [B, T, 64]
        tail = None if cache is None else cache.last_key
        if tail is None:
            tail = torch.zeros_like(key_flat[:, :1])
        k_flat = torch.cat((tail, key_flat[:, :-1]), 1)
        src, p1, p2 = x, prev, prev2
        start = 0
        if cache is not None:
            take = x.size(1)
            start, end = cache.pos, cache.pos + take
            cache.save_key(key_flat)
            kk, vv = cache.copy_kv.unbind()
            kk[:, start:end].copy_(k_flat[:, :take].masked_fill((x[:, :take] == v11_core.BOS)[..., None], 0.0))
            vv[:, start:end, : v.size(-1)].copy_(v[:, :take])
            width = end
            k_flat, v = kk[:, :width].to(k_flat.dtype), vv[:, :width, : v.size(-1)].to(v.dtype)
            src, p1, p2 = (
                cache.ids[:, 2 : width + 2],
                cache.ids[:, 1 : width + 1],
                cache.ids[:, :width],
            )
        elif v11_core.rounded_reference(self, h):
            k_flat, v = k_flat.bfloat16().float(), v.bfloat16().float()
            width = x.size(1)
        else:
            width = x.size(1)

        k_h = k_flat.unflatten(-1, (2, 32))
        v_h = v.unflatten(-1, (2, 32))

        if isinstance(allowed, v11_core.FlexDocuments):
            allowed = v11_core.document_mask(allowed.docs)
        if allowed is None:
            col = torch.arange(x.size(1), device=x.device)
            allowed = (col[None, :] <= col[:, None])[None]
        legal = (
            allowed
            & ((src != v11_core.BOS) & (src != v11_core.MISSING) & (p1 != v11_core.MISSING))[:, None, :]
            & (x != v11_core.BOS)[:, :, None]
        )
        same = (x[:, :, None] == p1[:, None, :]) & ((p1 != v11_core.BOS) & (p1 != v11_core.MISSING))[:, None, :]
        two = same & (prev[:, :, None] == p2[:, None, :]) & (p2 != v11_core.MISSING)[:, None, :]

        q_pos = torch.arange(start, start + x.size(1), device=x.device)
        k_pos = torch.arange(0, width, device=x.device)
        dist = (q_pos[:, None] - k_pos[None, :]).clamp_min(0)
        log_dist = torch.log1p(dist.float())[None]
        is_self = (dist == 0).float()[None]

        ctrl = self.head_ctrl(h).float()
        mix_base, rec0_raw, rec1_raw, self0_raw = ctrl.unbind(-1)
        rec_0 = 2.0 * torch.tanh(rec0_raw)[..., None]
        rec_1 = 2.0 * torch.tanh(rec1_raw)[..., None]
        self_0 = 2.0 * torch.tanh(self0_raw)[..., None]
        self_1 = 2.0 * torch.tanh(self.self_bias_1.float())

        scale = self.log_scale.clamp(math.log(0.125), math.log(4.0)).exp() / math.sqrt(32.0)
        present = legal.any(-1)
        confirmed = same & (p2 != v11_core.MISSING)[:, None, :]

        alphas, ctxs, peaks, sharps, extras, lifts = [], [], [], [], [], []
        for m, (rec_m, self_m) in enumerate(((rec_0, self_0), (rec_1, self_1))):
            sc = v11_core.tile_bmm(self, q[:, :, m], k_h[:, :, m].transpose(1, 2)).float() * scale[m]
            sc = sc + self.beta1[m] * same + self.beta2[m] * two + rec_m * log_dist + self_m * is_self
            c_proxy = None if cache is None else _HeadAlignCache(cache, m)
            sc, extra_m, lift_m = self.witness[m](sc, legal, confirmed, c_proxy)
            att_m = v11_core.masked_attention(sc, legal)
            ctx_m = v11_core.tile_bmm(self, att_m, v_h[:, :, m].float()).float()
            peak_m = (
                sc.masked_fill(~legal, torch.finfo(sc.dtype).min).amax(-1).masked_fill(~present, 0.0)
            )
            sharp_m = att_m.amax(-1).clamp_min(1e-6).log().masked_fill(~present, 0.0)
            alphas.append(att_m)
            ctxs.append(ctx_m)
            peaks.append(peak_m)
            sharps.append(sharp_m)
            extras.append(extra_m)
            lifts.append(lift_m)

        mix_logit = (
            mix_base
            + self.u_cmp[0] * (peaks[0] - peaks[1])
            + self.u_cmp[1] * (sharps[0] - sharps[1])
            + self.u_cmp[2] * (lifts[0] - lifts[1])
        )
        pi0 = v11_core.gate_sigmoid(self, mix_logit)
        pi1 = 1.0 - pi0
        alpha = pi0[..., None] * alphas[0] + pi1[..., None] * alphas[1]
        ctx = torch.cat((ctxs[0], ctxs[1]), dim=-1)
        peak_mix = pi0 * peaks[0] + pi1 * peaks[1]
        gate = (
            self.gate(torch.cat((h, ctx.to(h.dtype), peak_mix.to(h.dtype)[..., None]), -1)).float().squeeze(-1)
            + pi0 * extras[0]
            + pi1 * extras[1]
            + self.w_sharp[0] * sharps[0]
            + self.w_sharp[1] * sharps[1]
        )
        if self.training and self.dropout:
            draw = torch.rand(gate.shape, device=x.device) if draw is None else draw
            present = present & (draw >= self.drop_buf)
        detail = dict(
            lift=(pi0 * lifts[0] + pi1 * lifts[1]).detach(),
            pi0=pi0.detach(),
            guard_weight=self.confidence,
            pre_gate=gate,
        )
        lam = torch.where(present, v11_core.gate_sigmoid(self, gate), 0.0)
        return dict(alpha=alpha, src=src, lam=lam, gate_logit=gate, enabled=present, **detail)


class ModMOLSSemantic(nn.Module):
    """N5: Match-aware rank-64 bilinear SharedSemBank reader + per-reader GF(2^k) MOLS-2."""

    decode_tie = 2.0**-15

    def __init__(self, c, mode="xor", *, wake_init=False):
        super().__init__()
        self.c = c
        if mode != "xor":
            raise ValueError("the arena requires LatinXOR")
        h, n, d, v = c.sem_heads, c.sem_side, c.sem_key, c.sem_value
        self.top = min(n * n, 4)
        self.shortlist = min(n * n, 8)
        self.pre = v11_core.norm(c.d)
        self.query = v11_core.Linear(c.d, 2 * h * d, bias=False)
        self.log_tau = nn.Parameter(torch.full((h,), math.log(8.0)))
        for name in ("b1", "b2", "ema1", "ema2"):
            self.register_buffer(name, torch.zeros(h, n))
        self.register_buffer("offset", torch.arange(h).view(1, 1, h, 1) * n * n, persistent=False)
        self.read = v11_core.norm(h * v)
        self.out = v11_core.Linear(h * v, c.d, bias=False)
        self.gate = v11_core.Linear(c.d + h * v, 1)
        out_std = 0.02 / math.sqrt((2 if wake_init else 6) * c.layers)
        nn.init.normal_(self.out.weight, std=out_std)
        nn.init.normal_(self.gate.weight, std=0.01)
        nn.init.constant_(self.gate.bias, -0.3 if wake_init else -1.0)
        # N5 additions
        self.u2 = nn.Parameter(torch.randn(h, n, 8) / math.sqrt(8.0))
        self.eta1 = nn.Parameter(torch.zeros(h))
        self.eta2 = nn.Parameter(torch.zeros(h))
        self.w_match = nn.Parameter(torch.zeros(h))
        self.w_sharp = nn.Parameter(torch.zeros(h))
        self.mod_a = v11_core.Linear(c.d, 64, bias=False)
        self.mod_b = v11_core.Linear(64, h * v, bias=False)
        nn.init.normal_(self.mod_a.weight, std=0.02)
        nn.init.zeros_(self.mod_b.weight)

    def scores(self, z, bank):
        c = self.c
        q = self.query(z).reshape(-1, c.sem_heads, 2, c.sem_key).transpose(0, 1)
        a, b = F.normalize(q, dim=-1, eps=1e-8).unbind(2)
        tau = self.log_tau.clamp(math.log(2.0), math.log(32.0)).exp()[:, None, None]
        left = v11_core.tile_bmm(self, a, F.normalize(bank.k1, dim=-1).mT) * tau
        right = v11_core.tile_bmm(self, b, F.normalize(bank.k2, dim=-1).mT) * tau

        def cos(x, u):
            return v11_core.tile_bmm(self, F.normalize(x, dim=-1), F.normalize(u, dim=-1).mT)

        d1 = cos(torch.cat((a[..., :8], b[..., :8]), -1), bank.u)
        d2 = cos(torch.cat((a[..., 8:12], b[..., 8:12]), -1), self.u2)
        return left, right, d1 - d1.mean(-1, keepdim=True), d2 - d2.mean(-1, keepdim=True), tau, a

    def bonus(self, d1, d2, i, j, tau):
        n = self.c.sem_side
        poly = 0x43 if n == 64 else 0x83
        j_mul2 = ((j << 1) ^ torch.where((j & (n >> 1)) != 0, poly, 0)) & (n - 1)
        lam1 = (tau / 16.0) * F.softplus(self.eta1.view(-1, 1, 1) + _INV_SOFTPLUS_1)
        lam2 = (tau / 16.0) * torch.tanh(self.eta2.view(-1, 1, 1))
        return lam1 * d1.gather(-1, i ^ j) + lam2 * d2.gather(-1, i ^ j_mul2)

    def tie_order(self, descending, slots, k):
        breaks = descending[..., :-1] - descending[..., 1:] > self.decode_tie
        group = F.pad(breaks.long(), (1, 0)).cumsum(-1)
        key = group * (self.c.sem_side**2) + slots
        return key.topk(k, largest=False).indices

    def select(self, left, right, d1, d2, tau, replay=None, layer=None):
        n = self.c.sem_side
        with torch.no_grad():
            stable = not self.training and left.device.type == "cpu"
            extra = int(stable or replay is not None)
            count = min(n * n, self.shortlist + extra)
            scores, i, j = v11_semantic.marginal_top(left + self.b1[:, None], right + self.b2[:, None], count)
            m = self.shortlist
            if stable:
                chosen = self.tie_order(scores, i * n + j, m)
                i, j = i.gather(-1, chosen), j.gather(-1, chosen)
                shortlist_scores = scores.gather(-1, chosen)
            else:
                i, j = i[..., :m], j[..., :m]
                shortlist_scores = scores[..., :m]
            ranked = shortlist_scores + self.bonus(d1, d2, i, j, tau)
            if self.top < m:
                best, order = ranked.topk(min(m, self.top + extra))
                if stable:
                    choice = self.tie_order(best, (i * n + j).gather(-1, order), self.top)
                    order = order.gather(-1, choice)
                else:
                    order = order[..., : self.top]
                i, j = i.gather(-1, order), j.gather(-1, order)
            if replay is not None:
                close = torch.zeros_like(scores[..., :1], dtype=torch.bool)
                if count > m:
                    close = scores[..., m - 1 : m] - scores[..., m : m + 1] <= self.decode_tie
                if self.top < m:
                    k = self.top
                    close = close | (best[..., k - 1 : k] - best[..., k : k + 1] <= self.decode_tie)
                ids = replay.resolve(layer, i * n + j, close)
                i, j = ids // n, ids % n
        raw = left.gather(-1, i) + right.gather(-1, j) + self.bonus(d1, d2, i, j, tau)
        prob = raw.softmax(-1)
        match_q = raw.amax(-1) / tau.squeeze(-1)
        sharp_q = prob.amax(-1).clamp_min(1e-6).log()
        return i * n + j, prob, match_q, sharp_q

    def route(self, h, bank, replay=None, layer=None):
        with torch.autocast(h.device.type, enabled=False):
            z = self.pre(h.float())
            left, right, d1, d2, tau, query = self.scores(z, bank)
            ids, prob, match_q, sharp_q = self.select(left, right, d1, d2, tau, replay, layer)
            shape = (*h.shape[:2], self.c.sem_heads, self.top)
            m_shape = (*h.shape[:2], self.c.sem_heads)
            return (
                z,
                ids.transpose(0, 1).reshape(shape),
                prob.transpose(0, 1).reshape(shape),
                query,
                match_q.transpose(0, 1).reshape(m_shape),
                sharp_q.transpose(0, 1).reshape(m_shape),
            )

    def forward(self, h, info, bank, replay=None, layer=None, dynamic=None, ids=None, cache=None):
        z, idx, prob, query, match_q, sharp_q = self.route(h, bank, replay, layer)
        v = bank.values(idx + self.offset)
        read = self.read((v * prob[..., None]).sum(-2).flatten(-2))
        if dynamic is not None:
            read = read + dynamic(z, query, ids, cache)
        g_base = self.gate(torch.cat((z, read), -1)).float()
        head_bias = (self.w_match * match_q + self.w_sharp * sharp_q).unsqueeze(-1)
        chan_mod = self.mod_b(self.mod_a(z)).float().unflatten(-1, (self.c.sem_heads, self.c.sem_value))
        gate = v11_core.gate_sigmoid(self, g_base.unsqueeze(-1) + head_bias + chan_mod).flatten(-2)
        weights = prob.detach()
        if self.training:
            idx, permutation = idx.sort(dim=-1)
            weights = weights.gather(-1, permutation)
        info.update(slots=idx, probs=weights, gate=gate.detach().mean(-1))
        return h + self.out(read * gate.to(read.dtype))

    @torch.no_grad()
    def usage(self, slots, valid):
        n, h = self.c.sem_side, self.c.sem_heads
        ids = slots.permute(2, 0, 1, 3).reshape(h, -1)
        weight = valid.flatten().float().repeat_interleave(self.top)[None].expand_as(ids)
        denom = weight[0].sum()
        counts = tuple(
            torch.zeros_like(self.b1).scatter_add_(1, side, weight) for side in (ids // n, ids % n)
        )
        return counts, denom

    @torch.no_grad()
    def commit(self, counts, denom):
        if not self.training:
            return
        for count, bias, ema in zip(counts, (self.b1, self.b2), (self.ema1, self.ema2), strict=True):
            relative = count * (self.c.sem_side / denom.clamp_min(1.0)) - 1.0
            present = denom > 0
            ema.lerp_(relative.clamp(-1.0, 4.0), 0.15 * present.float())
            updated = bias - 0.025 * (2.0 * ema).tanh()
            bias.copy_(
                torch.where(present, (updated - updated.mean(-1, keepdim=True)).clamp(-6.0, 6.0), bias)
            )

    @torch.no_grad()
    def after_step(self, slots, valid):
        if self.training:
            self.commit(*self.usage(slots, valid))


class V25Cache(v11_cache.Cache):
    """Extends v11_cache.Cache with G2 kshift_prev and N4 dual_align carry for exact decode parity."""

    def __init__(self, m):
        super().__init__(m)
        self._dual_align = None
        self._kshift_prev = [None] * m.c.layers

    def reset(self):
        super().reset()
        self._dual_align = None
        self._kshift_prev = [None] * self.model.c.layers

    def make_room(self, x):
        cut = int(self.start.item()) if torch.is_tensor(self.start) else int(self.start)
        will_compact = (
            self.pending is None
            and self.pos + x.size(1) > self.model.c.context
            and x[0, 0].item() != v11_core.BOS
        )
        if will_compact and self._dual_align is not None:
            saved_dual = [a[:, :, cut:].clone() for a in self._dual_align]
        else:
            saved_dual = None
        # Temporarily ensure last_alignment is non-None if DualCopyDoc didn't populate it
        if will_compact and self.copy_kv is not None and self.last_alignment is None and saved_dual is not None:
            self.last_alignment = self._dual_align[0]
        super().make_room(x)
        if saved_dual is not None:
            self._dual_align = saved_dual


def _apply_nope_kshift(k, theta, rel, nope_mask, cache=None, idx=0):
    """BOS-safe 1-token key shift strictly on position-free NoPE channels, with decode cache carry."""
    alpha = 1.5 * torch.tanh(theta.float())
    if cache is not None and cache.pos > 0:
        prev_carry = cache._kshift_prev[idx]
        if prev_carry is None:
            prev_carry = torch.zeros_like(k[..., :1, :])
        prev = torch.cat((prev_carry.to(k.dtype), k[..., :-1, :]), dim=-2)
    else:
        prev = F.pad(k[..., :-1, :], (0, 0, 1, 0))
    if cache is not None and cache.pending is None:
        cache._kshift_prev[idx] = k[..., -1:, :].detach().clone()
    m = (rel >= 1).to(k.dtype)[:, None, :, None]
    delta = (prev - k) * nope_mask.to(device=k.device, dtype=k.dtype)
    return k + alpha.view(1, -1, 1, 1).to(k.dtype) * m * delta


def _v25_block_attention(self, z_q, rope, allowed, cache, idx, value0, route, rel, *, z_k=None, z_v=None):
    c = self.c
    q = self.q(z_q).unflatten(-1, (c.heads, c.head))
    if z_k is None and z_v is None:
        k, v = self.kv(z_q).unflatten(-1, (2, c.kv, c.head)).unbind(2)
    else:
        kv_half = c.kv * c.head
        k = _linear_slice(self, z_k, self.kv.weight[:kv_half]).unflatten(-1, (c.kv, c.head))
        v = _linear_slice(self, z_v, self.kv.weight[kv_half:]).unflatten(-1, (c.kv, c.head))
    q = self.rotate(self.qn(q).to(v.dtype), rope).transpose(1, 2)
    k = self.rotate(self.kn(k).to(v.dtype), rope).transpose(1, 2)
    v = v.transpose(1, 2)
    if getattr(self, "kshift_theta", None) is not None:
        k = _apply_nope_kshift(k, self.kshift_theta, rel, self.nope_mask, cache=cache, idx=idx)
    if idx == 0:
        value0 = v
    elif route is not None and hasattr(route, "mix_values"):
        v = route.mix_values(v, value0)
    elif route is not None:
        mix = route.value_logits.sigmoid().to(v.dtype).view(1, -1, 1, 1)
        if v11_core.stable_cpu(self, v):
            v = torch.lerp(v.double(), value0.double(), mix.double()).float()
        else:
            v = torch.lerp(v, value0, mix)
    if cache is not None:
        k, v = cache.store(idx, k, v)
    elif v11_core.rounded_reference(self, z_q):
        k, v = k.bfloat16().float(), v.bfloat16().float()
    if isinstance(allowed, v11_core.FlexDocuments):
        out = allowed.attend(q, k, v)
    else:
        out = v11_core.tile_attention(
            q,
            k,
            v,
            is_causal=allowed is None,
            attn_mask=None if allowed is None else allowed[:, None],
            training=self.training,
        )
    return out.transpose(1, 2), value0


def _v25_block_forward(self, x, rope, allowed, cache, idx, value0, route, rel, *, trial=False):
    h_q, c1 = self.hc[0](x)
    p_q = self.pre(h_q)
    z_q = self.canon[0](p_q, rel, cache, idx, 0)
    if getattr(self, "bus_attn", None) is not None:
        x0, x1 = x.unbind(-2)
        diff0 = x0 - x1
        g_k, g_v = torch.tanh(self.bus_attn(p_q).float()).to(x0.dtype).unbind(-1)
        z_k = self.pre(h_q + g_k.unsqueeze(-1) * diff0)
        z_v = self.pre(h_q + g_v.unsqueeze(-1) * diff0)
        a, value0 = _v25_block_attention(
            self, z_q, rope, allowed, cache, idx, value0, route, rel, z_k=z_k, z_v=z_v
        )
    else:
        a, value0 = _v25_block_attention(self, z_q, rope, allowed, cache, idx, value0, route, rel)
    a = a * v11_core.gate_sigmoid(self, self.output_gate(z_q)).unsqueeze(-1)
    x = self.hc[0].write(x, c1, self.out(a.flatten(2)))

    h_1, c2 = self.hc[1](x)
    p_1 = self.post(h_1)
    z_1 = self.canon[1](p_1, rel, cache, idx, 1)
    if self.experts is not None and getattr(self, "bus_moe", None) is not None:
        x0, x1 = x.unbind(-2)
        diff1 = x0 - x1
        g_sh, g_rt = torch.tanh(self.bus_moe(p_1).float()).to(x0.dtype).unbind(-1)
        z_shared = self.post(h_1 + g_sh.unsqueeze(-1) * diff1)
        z_router = self.post(h_1 + g_rt.unsqueeze(-1) * diff1)
        shared_out = self.mlp(z_shared)
        delta, info = self.experts(z_1, shared_out, router_in=z_router, trial=trial)
    elif self.experts is not None:
        delta, info = self.experts(z_1, self.mlp(z_1), trial=trial)
    else:
        delta, info = self.mlp(z_1), None
    return self.hc[1].write(x, c2, delta), value0, info


def _v25_model_features(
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
        return v11_models.join_rows(outputs)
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
    a, b = v11_core.history_ids(ids, cache)
    rel, allowed = (
        prepared
        if prepared is not None
        else v11_core.masks(ids, cache, isolated, pack=self.pack_documents if cache is None else None)
    )
    local = v11_core.sliding_mask(allowed, ids, cache, self.window) if self.local_layers else None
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
        replay = v11_core.PrefixRouting(self, ids, cache)
    value0 = checkpoints = None
    streams = v11_frontier.seed_streams(x, self.streams)
    has_crossbus = getattr(self, "has_crossbus", False)
    for i, block in enumerate(self.layers):
        h = v11_frontier.read_streams(streams)
        before = h
        if i % self.c.depth_stride == 0:
            anchor = F.rms_norm(h.float(), (self.c.d,), eps=1e-5).unsqueeze(-2)
            checkpoints = anchor if i == 0 else torch.cat((checkpoints, anchor), -2)
        route = None
        if i:
            route = self.depth[str(i)]
            h, info["depth"][str(i)] = route(h, checkpoints)
        if not has_crossbus:
            if i in self.c.static_layers:
                h = self.memory.inject(h, mem, self.c.static_layers.index(i))
            if str(i) in self.semantic:
                detail = {}
                dynamic = self.fast if i == self.c.readers[-1] else None
                h = self.semantic[str(i)](h, detail, self.bank, replay, str(i), dynamic, ids, cache)
                info["semantic"][str(i)] = detail
                if addresses_only and i == self.c.readers[-1]:
                    return None, info
            streams = streams + (h - before).unsqueeze(-2)
        else:
            streams = streams + (h - before).unsqueeze(-2)
            if i in self.c.static_layers:
                idx_s = self.c.static_layers.index(i)
                r, w0, w1 = torch.tanh(self.mem_bus_static[idx_s].float()).unbind(-1)
                x0, x1 = streams.unbind(-2)
                h_cur = v11_frontier.read_streams(streams)
                h_in = h_cur + r.to(x0.dtype) * (x0 - x1)
                delta_m = self.memory.inject(h_in, mem, idx_s) - h_in
                streams = torch.stack(
                    (x0 + (1.0 + w0.to(x0.dtype)) * delta_m, x1 + (1.0 + w1.to(x0.dtype)) * delta_m),
                    -2,
                )
            if str(i) in self.semantic:
                idx_r = self.c.readers.index(i)
                r, w0, w1 = torch.tanh(self.mem_bus_sem[idx_r].float()).unbind(-1)
                x0, x1 = streams.unbind(-2)
                h_cur = v11_frontier.read_streams(streams)
                h_in = h_cur + r.to(x0.dtype) * (x0 - x1)
                detail = {}
                dynamic = self.fast if i == self.c.readers[-1] else None
                h_out = self.semantic[str(i)](h_in, detail, self.bank, replay, str(i), dynamic, ids, cache)
                delta_m = h_out - h_in
                info["semantic"][str(i)] = detail
                if addresses_only and i == self.c.readers[-1]:
                    return None, info
                streams = torch.stack(
                    (x0 + (1.0 + w0.to(x0.dtype)) * delta_m, x1 + (1.0 + w1.to(x0.dtype)) * delta_m),
                    -2,
                )
        block_mask = local if i in self.local_layers else allowed
        streams, value0, details = block(streams, rope, block_mask, cache, i, value0, route, rel, trial=trial)
        if details is not None:
            info["moe"][str(i)] = details
    info["address_replays"] = int(replay is not None and replay.addresses is not None)
    if cache is not None:
        cache.save_streams(streams)
    if getattr(self, "has_backout", False):
        x0, x1 = streams.unbind(-2)
        beta = self.backout_beta.to(x0.dtype)
        h_fin = beta * x0 + (1.0 - beta) * x1
        rho = h_fin.float().square().mean(-1, keepdim=True).add(1e-5).sqrt()
        c_taps = checkpoints[..., 1:4, :].float()
        h_fin = (h_fin.float() - rho * (self.backout_lam.view(1, 1, 3, 1) * c_taps).sum(-2)).to(h_fin.dtype)
        h = self.final(h_fin)
    else:
        h = self.final(v11_frontier.read_streams(streams))
    info["pointer"] = self.pointer(
        h, ids, a, b, allowed, cache, None if draws is None else draws[1]
    )
    if cache is not None:
        cache.pos += ids.size(1)
    return h, info


def _v25_model_objective(self, x, y, isolated=None, prepared=None, *, trial=False, draws=None):
    if prepared is None:
        prepared = v11_core.masks(x, None, isolated, self.pack_documents if self.training else None)
    h, info = self.features(x, isolated=isolated, prepared=prepared, trial=trial, draws=draws)
    z = self.c.z_loss if self.training else 0.0
    weight = self.emb.weight[: v11_core.V]
    y = y.masked_fill(y == v11_core.BOS, -100)
    mix, base, penalty = v11_core.likelihood(
        h, weight, y, info["pointer"], self.c.chunk_tokens, z_loss=z
    )
    n = (y >= 0).sum().clamp_min(1)
    main, anchor = (mix + penalty).sum() / n, base.sum() / n
    info["draft_losses"] = main.new_empty(0)
    info["loss_parts"] = torch.stack((main, anchor)).detach()
    anchor_w = self.anchor_buf if hasattr(self, "anchor_buf") else self.anchor
    return main + anchor_w * anchor, info


def _attach_h3_buffers(model: v11_models.Model):
    """Attach 0-D GPU buffers for H3_RegAnneal (zero torch.compile recompiles)."""
    model.register_buffer("anchor_buf", torch.tensor(model.c.base_anchor, dtype=torch.float32), persistent=False)
    if not hasattr(model.memory, "drop_buf"):
        model.memory.register_buffer("drop_buf", torch.tensor(model.c.dropout, dtype=torch.float32), persistent=False)

        def static_fwd_buf(self_mem, a, b, z, draw=None):
            p = v11_core.hash_ngram(torch.stack((b, z), -1), self_mem.c.bi, 7639)
            q = v11_core.hash_ngram(torch.stack((a, b, z), -1), self_mem.c.tri, 9157)
            mem = torch.cat((self_mem.tables[0](p), self_mem.tables[1](q)), -1)
            if self_mem.training and self_mem.c.dropout:
                draw = torch.rand(len(z), 1, 1, device=z.device) if draw is None else draw
                mem = mem * (draw >= self_mem.drop_buf)
            return mem

        model.memory.forward = types.MethodType(static_fwd_buf, model.memory)

    if not hasattr(model.pointer, "drop_buf"):
        model.pointer.register_buffer(
            "drop_buf", torch.tensor(model.c.pointer_dropout, dtype=torch.float32), persistent=False
        )

        def copydoc_fwd_buf(self_ptr, h, x, prev2, prev, allowed, cache, draw=None):
            z = h
            q = self_ptr.qn(self_ptr.q(z).float())
            key = self_ptr.kn(self_ptr.k(z).float())
            v = self_ptr.v(z)
            tail = None if cache is None else cache.last_key
            if tail is None:
                tail = torch.zeros_like(key[:, :1])
            k = torch.cat((tail, key[:, :-1]), 1)
            src, p1, p2 = x, prev, prev2
            if cache is not None:
                take = x.size(1)
                start, end = cache.pos, cache.pos + take
                cache.save_key(key)
                kk, vv = cache.copy_kv.unbind()
                kk[:, start:end].copy_(k[:, :take].masked_fill((x[:, :take] == v11_core.BOS)[..., None], 0.0))
                vv[:, start:end, : v.size(-1)].copy_(v[:, :take])
                width = end
                k, v = kk[:, :width].to(k.dtype), vv[:, :width, : v.size(-1)].to(v.dtype)
                src, p1, p2 = (
                    cache.ids[:, 2 : width + 2],
                    cache.ids[:, 1 : width + 1],
                    cache.ids[:, :width],
                )
            elif v11_core.rounded_reference(self_ptr, h):
                k, v = k.bfloat16().float(), v.bfloat16().float()
            if isinstance(allowed, v11_core.FlexDocuments):
                allowed = v11_core.document_mask(allowed.docs)
            if allowed is None:
                col = torch.arange(x.size(1), device=x.device)
                allowed = (col[None, :] <= col[:, None])[None]
            legal = (
                allowed
                & ((src != v11_core.BOS) & (src != v11_core.MISSING) & (p1 != v11_core.MISSING))[:, None, :]
                & (x != v11_core.BOS)[:, :, None]
            )
            same = (x[:, :, None] == p1[:, None, :]) & ((p1 != v11_core.BOS) & (p1 != v11_core.MISSING))[:, None, :]
            two = same & (prev[:, :, None] == p2[:, None, :]) & (p2 != v11_core.MISSING)[:, None, :]
            score = v11_core.tile_bmm(self_ptr, q, k[..., :64].transpose(1, 2)).float() * (self_ptr.scale() / 8.0)
            score = score + self_ptr.beta1 * same + self_ptr.beta2 * two
            extra = 0.0
            detail = {}
            if self_ptr.witness is not None:
                score, extra, lift = self_ptr.witness(
                    score, legal, same & (p2 != v11_core.MISSING)[:, None, :], cache
                )
                detail["lift"] = lift.detach()
            present = legal.any(-1)
            att = v11_core.masked_attention(score, legal)
            high = (
                score.masked_fill(~legal, torch.finfo(score.dtype).min)
                .amax(-1)
                .masked_fill(~present, 0.0)
            )
            ctx = v11_core.tile_bmm(self_ptr, att, v[..., : self_ptr.dv]).float()
            gate = self_ptr.gate(torch.cat((h, ctx.to(h.dtype), high.to(h.dtype)[..., None]), -1)).float().squeeze(-1) + extra
            if self_ptr.training and self_ptr.dropout:
                draw = torch.rand(gate.shape, device=x.device) if draw is None else draw
                present = present & (draw >= self_ptr.drop_buf)
            if self_ptr.guard:
                detail.update(guard_weight=self_ptr.confidence, pre_gate=gate)
            lam = torch.where(present, v11_core.gate_sigmoid(self_ptr, gate), 0.0)
            return dict(alpha=att, src=src, lam=lam, gate_logit=gate, enabled=present, **detail)

        model.pointer.forward = types.MethodType(copydoc_fwd_buf, model.pointer)


def cooldown_ramp(progress: float, *, start: float = 0.80) -> float:
    """Smooth cosine cooldown ramp in [0, 1] over the final (1 - start) fraction."""
    if progress <= start:
        return 0.0
    if progress >= 1.0:
        return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * (progress - start) / (1.0 - start)))


@torch.no_grad()
def set_reg_anneal(model: v11_models.Model, progress: float, *, start: float = 0.80):
    """Update H3_RegAnneal 0-D buffers in-place (zero Dynamo graph recompiles)."""
    if "h3" not in getattr(model, "v25_flags", ()):
        return
    c = cooldown_ramp(progress, start=start)
    model.anchor_buf.fill_(0.08 - 0.07 * c)
    model.memory.drop_buf.fill_(0.15 * (1.0 - c))
    model.pointer.drop_buf.fill_(0.10 * (1.0 - c))


def _apply_folded_norm(block, fold_count: int):
    if fold_count <= 0:
        return
    old_w = block.post.weight.detach().clone()
    folded = v11_frontier.FoldedNorm(block.c.d, fold_count)
    with torch.no_grad():
        folded.weight.copy_(old_w[: block.c.d - fold_count])
    block.post = folded


def _reinit_shared_ffn(block, new_width: int, routed_active: int, seed: int):
    d = block.c.d
    base_w = 2304 if block.experts is not None else block.up.out_features
    scale = math.sqrt(base_w / (new_width + routed_active))
    std = 0.02 / math.sqrt(2 * block.c.layers) * scale
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        block.up = v11_core.Linear(d, new_width, bias=False)
        block.down = v11_core.Linear(new_width, d, bias=False)
        nn.init.normal_(block.down.weight, std=std)
    block.c = replace(block.c, ff=new_width)


def build_v25_model(arm_token: str, seed: int = SEED) -> v11_models.Model:
    """Construct any Kora v2.5 Dream arm or custom stack with exact iso-param/FLOP/KV parity."""
    canon, flags = resolve_arm(arm_token)
    torch.manual_seed(seed)
    cfg = v11_models.Config(readers=(6, 9, 11)) if "g4" in flags else v11_models.Config()
    m = v11_models.Model("E4_MoE_NoMTP", c=cfg)
    m.arena_name = canon
    m.v25_flags = flags
    m.moe_experts = 18 if "g1" in flags else 12
    m.moe_top_k = 3 if "g1" in flags else 2
    m.routed_width = 384 if "g1" in flags else 576
    m.has_kshift = "g2" in flags
    m.has_backout = "g3" in flags
    m.has_crossbus = "n1" in flags
    m.has_skiphash = "n2" in flags
    m.has_odds_route = "n3" in flags
    m.has_dual_copy = "n4" in flags
    m.has_sem_mols = "n5" in flags

    # 1. Exact shared FFN trim table across all composable architectural flags
    trim_by_layer = {}
    if "n5" in flags:
        for i in range(2, 8):
            trim_by_layer[i] = trim_by_layer.get(i, 0) + 24
        trim_by_layer[8] = trim_by_layer.get(8, 0) + 6
    if "n1" in flags:
        trim_by_layer[8] = trim_by_layer.get(8, 0) + 20
    if "g1" in flags:
        trim_by_layer[9] = trim_by_layer.get(9, 0) + 24
    if "n4" in flags:
        trim_by_layer[9] = trim_by_layer.get(9, 0) + 2

    # 2. MoE experts (G1 / N3 / N1 router_in) + shared FFN trims
    routed_active = m.moe_top_k * m.routed_width  # 1152 for both 12x576 top-2 and 18x384 top-3
    for i in m.sites:
        blk = m.layers[i]
        trim = trim_by_layer.get(i, 0)
        new_shared = blk.c.ff - trim
        if trim:
            _reinit_shared_ffn(blk, new_shared, routed_active, (seed + 88100 + i) % 2**63)
        if "g1" in flags or "n3" in flags or "n1" in flags:
            scale = math.sqrt(2304.0 / (new_shared + routed_active))
            std = 0.02 / math.sqrt(2 * m.c.layers) * scale
            if "g1" in flags:
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed((seed + 88200 + i) % 2**63)
                    blk.experts = V25RoutedExperts(
                        m.c.d, m.routed_width, std, experts=18, top_k=3, odds=("n3" in flags)
                    )
            else:
                # Preserve exact F0 expert & router initial weights when E=12, K=2!
                old = blk.experts
                new_exp = V25RoutedExperts(
                    m.c.d, m.routed_width, std, experts=12, top_k=2, odds=("n3" in flags)
                )
                with torch.no_grad():
                    new_exp.up.copy_(old.up)
                    new_exp.down.copy_(old.down)
                    new_exp.router.weight.copy_(old.router.weight)
                blk.experts = new_exp

    # 3. G2: NoPE KeyShift
    if "g2" in flags:
        for blk in m.layers:
            blk.kshift_theta = nn.Parameter(torch.zeros(blk.c.kv, dtype=torch.float32))
            blk.register_buffer("nope_mask", _NOPE_CPU.clone(), persistent=False)

    # 4. N1: CrossBus (Q/K/V, Shared/Routed/Router, Tri-Memory steering)
    if "n1" in flags:
        for i, blk in enumerate(m.layers):
            blk.bus_attn = v11_core.Linear(m.c.d, 2, bias=True)
            nn.init.zeros_(blk.bus_attn.weight)
            nn.init.zeros_(blk.bus_attn.bias)
            if blk.experts is not None:
                blk.bus_moe = v11_core.Linear(m.c.d, 2, bias=True)
                nn.init.zeros_(blk.bus_moe.weight)
                nn.init.zeros_(blk.bus_moe.bias)
        m.mem_bus_static = nn.Parameter(torch.zeros(len(m.c.static_layers), 3))
        m.mem_bus_sem = nn.Parameter(torch.zeros(len(m.c.readers), 3))

    # 5. G3: DepthBackout
    if "g3" in flags:
        m.backout_lam = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        m.backout_beta = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))

    # 6. N2: SkipHashEngram
    if "n2" in flags:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((seed + 101) % 2**63)
            m.memory = SkipHashStatic(m.c)

    # 7. N4: DualCopyDoc
    if "n4" in flags:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((seed + 317) % 2**63)
            m.pointer = DualCopyDoc(m.c)

    # 8. N5: SemModMOLS (and/or H5 ControlWake Semantic init)
    if "n5" in flags:
        wake = "h5" in flags
        new_sem = nn.ModuleDict()
        for r in m.c.readers:
            key = str(r)
            old_r = m.semantic[key]
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((seed + 88500 + r) % 2**63)
                mod_r = ModMOLSSemantic(m.c, "xor", wake_init=wake)
            # Copy base reader weights so N5 is strictly neutral at step 0 vs F0!
            with torch.no_grad():
                mod_r.pre.weight.copy_(old_r.pre.weight)
                mod_r.query.weight.copy_(old_r.query.weight)
                mod_r.log_tau.copy_(old_r.log_tau)
                mod_r.read.weight.copy_(old_r.read.weight)
                mod_r.gate.weight.copy_(old_r.gate.weight)
                if not wake:
                    mod_r.out.weight.copy_(old_r.out.weight)
                    mod_r.gate.bias.copy_(old_r.gate.bias)
            new_sem[key] = mod_r
        m.semantic = new_sem
    elif "h5" in flags:
        out_std = 0.02 / math.sqrt(2 * m.c.layers)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((seed + 88900) % 2**63)
            for key in m.semantic:
                nn.init.normal_(m.semantic[key].out.weight, std=out_std)
                nn.init.constant_(m.semantic[key].gate.bias, -0.3)

    # 9. H5: DepthRoute wake init
    if "h5" in flags:
        with torch.no_grad():
            for route in m.depth.values():
                route.identity_logit.fill_(2.2)
                route.value_logits.fill_(-1.5)

    # 10. Exact FoldedNorm scalar compensation on dense layers (L0, L1, L10, L11)
    fold_by_layer = {
        0: 55 if "n1" in flags else 0,
        1: (8 if "n3" in flags else 0) + (48 if "n5" in flags else 0),
        10: (4 if "g3" in flags else 0) + (15 if "n4" in flags else 0),
        11: 48 if "g2" in flags else 0,
    }
    for layer_i, count in fold_by_layer.items():
        _apply_folded_norm(m.layers[layer_i], count)

    # 11. Bind unified block & model methods whenever any architectural/H3 flag requires them
    if flags & {"g2", "n1"}:
        for blk in m.layers:
            blk.forward = types.MethodType(_v25_block_forward, blk)
    if flags & {"g3", "n1"}:
        m.features = types.MethodType(_v25_model_features, m)
    if "h3" in flags:
        _attach_h3_buffers(m)
        m.objective = types.MethodType(_v25_model_objective, m)

    # Bind V25Cache maker so cache parity & rollback work across G2 and N4 too
    def make_v25_cache(self_m, draft=False):
        if draft:
            raise ValueError("Kora v2.5 No-MTP arm has no draft cache")
        return V25Cache(self_m)

    m.make_cache = types.MethodType(make_v25_cache, m)

    # Re-apply cache_dtype flags to all newly created submodules
    m.cache_dtype = m.cache_dtype
    m.configure_dispatch("tiled")
    return m


def v25_routing_stats(details: dict, valid: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Compile-safe routing statistics supporting both E=12 and E=18."""
    with torch.no_grad():
        rows = []
        for record in details.values():
            counts = v11_dispatch.histogram(record["ids"], num_experts, valid)
            extra = torch.stack(
                (
                    record["overflow"].float(),
                    record["work"].float(),
                    record["counts"].max().float(),
                    (record["shared_ms"] * valid).sum(),
                    (record["routed_ms"] * valid).sum(),
                    (record["margin"] * valid).sum(),
                    (record["probs"].amax(-1) * valid).sum(),
                )
            )
            rows.append(torch.cat((counts.float(), extra)))
        return (
            torch.stack(rows)
            if rows
            else valid.new_zeros((0, num_experts + 7), dtype=torch.float32)
        )


def v25_census(model: v11_models.Model) -> dict:
    """Exact stored & active parameter accounting for any Kora v2.5 arm."""
    total = sum(p.numel() for p in model.parameters())
    e = getattr(model, "moe_experts", 12)
    k = getattr(model, "moe_top_k", 2)
    routed_params = sum(
        blk.experts.up.numel() + blk.experts.down.numel()
        for blk in model.layers
        if blk.experts is not None
    )
    inactive = routed_params * (e - k) // e
    active = total - inactive
    return dict(
        arm=getattr(model, "arena_name", model.name),
        flags=sorted(getattr(model, "v25_flags", ())),
        stored_params=int(total),
        active_params=int(active),
        inactive_params=int(inactive),
        routed_params=int(routed_params),
        experts=int(e),
        top_k=int(k),
        readers=list(model.c.readers),
    )


def v25_diagnostics(model: v11_models.Model) -> dict:
    """Read-only post-training telemetry across all enabled G, H, and N mechanisms."""
    flags = getattr(model, "v25_flags", frozenset())
    diag: dict = {}
    if "g2" in flags:
        alphas = [
            [round(float(1.5 * math.tanh(v)), 4) for v in blk.kshift_theta.detach().cpu().tolist()]
            for blk in model.layers
        ]
        diag["g2_kshift_max_abs"] = max(abs(x) for row in alphas for x in row)
        diag["g2_kshift_alpha"] = alphas
    if "g3" in flags:
        diag["g3_backout_lam"] = [round(float(v), 5) for v in model.backout_lam.detach().cpu().tolist()]
        diag["g3_backout_beta"] = round(float(model.backout_beta.detach().cpu().item()), 5)
    if "n1" in flags:
        diag["n1_mem_bus_static"] = [
            [round(math.tanh(v), 4) for v in row] for row in model.mem_bus_static.detach().cpu().tolist()
        ]
        diag["n1_mem_bus_sem"] = [
            [round(math.tanh(v), 4) for v in row] for row in model.mem_bus_sem.detach().cpu().tolist()
        ]
    if "n3" in flags:
        diag["n3_odds_alpha"] = {
            str(i): round(float(F.softplus(model.layers[i].experts.odds_theta.detach().float()).clamp_max(2.0).item()), 4)
            for i in model.sites
        }
    if "n4" in flags:
        ptr = model.pointer
        diag["n4_beta1"] = [round(float(v), 4) for v in ptr.beta1.detach().cpu().tolist()]
        diag["n4_beta2"] = [round(float(v), 4) for v in ptr.beta2.detach().cpu().tolist()]
        diag["n4_w_sharp"] = [round(float(v), 4) for v in ptr.w_sharp.detach().cpu().tolist()]
        diag["n4_u_cmp"] = [round(float(v), 4) for v in ptr.u_cmp.detach().cpu().tolist()]
    if "n5" in flags:
        diag["n5_sem"] = {
            k: dict(
                eta1=[round(float(v), 4) for v in r.eta1.detach().cpu().tolist()],
                eta2=[round(float(v), 4) for v in r.eta2.detach().cpu().tolist()],
                w_match=[round(float(v), 4) for v in r.w_match.detach().cpu().tolist()],
                w_sharp=[round(float(v), 4) for v in r.w_sharp.detach().cpu().tolist()],
            )
            for k, r in model.semantic.items()
        }
    lag_shares = []
    for blk in model.layers:
        for cmod in blk.canon:
            w = cmod.weight.detach().float()
            tot = w.square().sum().item()
            lag_shares.append(w[1:].square().sum().item() / max(tot, 1e-12))
    diag["canon_lag_energy_mean"] = round(float(sum(lag_shares) / len(lag_shares)), 5)
    diag["canon_lag_energy_max"] = round(float(max(lag_shares)), 5)
    diag["depth_id_logits"] = {
        k: round(float(r.identity_logit.detach().cpu().item()), 4) for k, r in model.depth.items()
    }
    return diag
