"""Kora v2.7 (Wave 11) Unified Local Challenger Suite (Neon Z1-Z5 + Opus W1-W5).

Every arm builds cleanly on top of the verified Kora v2.5 / v2.6 champions
(103,823,888 stored / 56,637,968 active / 119,826,562 matrix FLOPs /
12,582,912 + 262,144 B KV) with exact zero stored/active/KV delta,
non-positive matrix FLOP delta, 0.0 causal & cross-BOS leakage, 24/24 chunked
decode parity, r % 32 == 0 NorMuon alignment, and Pass-3 ROCm compatibility.
"""

from __future__ import annotations

import math
import sys
import types
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_V25_DIR = _ROOT / "kora_v25"
_V26_DIR = _ROOT / "kora_v27"
for _p in (str(_V26_DIR), str(_V25_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v11_core  # noqa: E402
import v11_frontier  # noqa: E402
import v11_models  # noqa: E402
import v11_moe  # noqa: E402
import v11_semantic  # noqa: E402
import v25_arms  # noqa: E402
import v26_arms  # noqa: E402

SEED = v26_arms.SEED
W1_BI_MOD = 81_320

# Wave 11 (Kora v2.7) flags — orthogonal to v2.6 flags (j1..j5, p1..p5, q1..q5)
V27_NEW_FLAGS = (
    # Neon Wave 11 live-checkpoint breakthroughs (Z1-Z5)
    "z1",  # SemResurrect: per-head RMSNorm(64), soft-capped anti-death gate w/ match+sharp, rms(h)-matched residual
    "z2",  # DepthNormEngram: per-slice RMSNorm(16), slice gains, unit-RMS soft-capped gate, rms(h)-matched residual
    "z3",  # IsoTiedEmb: stop-grad rank-1 cone projection + spherical norm-preserving rank-8 input adapter (L0 only)
    "z4",  # SpectralGQADiff: RoPE-commuting 4-band query scaling + Gershgorin-bounded GQA sibling decorrelator
    "z5",  # SharedBoostRouter: residual-boosted MoE router using RMSNorm(shared.detach())
    # Opus 5.5 Wave 11 live-checkpoint breakthroughs (W1-W5)
    "w1",  # SemRecycle: delete dead SharedSemBank -> +830 deep FFN (L10 +416, L11 +414) + table-0 mod 81,320 + L10 fold -15
    "w2",  # WriteCeiling: attention hc[0] write ceiling 2 -> 4 (value- & slope-matched at z=0)
    "w3",  # BigramDensity: re-key table-1 4 slots (trigram x3 + dup skip) to 4 independent exact bigram hashes
    "w4",  # MoEDepthShift: move MoE sites L2..L9 -> L4..L11 (dense L0..L3 2304, MoE L4..L11 shared 1104)
    "w5",  # DenseTilt: shift 512 FFN units from each of L0/L1 to each of L10/L11
    # Hydrogen Wave 11 zero-inference-cost dynamics breakthroughs (D1-D5)
    "d1",  # SoftCenterVocabSinkhorn: smooth SNR gate + zero-drift mean centering on tied_vocab Sinkhorn
    "d2",  # BoundedControlTaper: control_vec wd=0.015 (mult 4->1.5) + token taper + depth/sem logit soft prior anchor
    "d3",  # MonotonicDeepPolishCapSWA: C1 monotonic tail polish (0.020, power=1.8) + capped Tri-SWA (W<=128)
    "d4",  # ZeroSyncDeviceZClip: host-sync-free two-domain ZClip (route 0.55 vs trunk 0.85)
    "d5",  # PrecondSubspaceBalance: (2,32,d) pointer.{q,k,v} split + pointer.v wd=0.01 + sparse beta2=0.99
)
ALL_FLAGS = v26_arms.V26_FLAGS + V27_NEW_FLAGS
ALL_FLAG_SET = frozenset(ALL_FLAGS)
V27_NEW_FLAG_SET = frozenset(V27_NEW_FLAGS)

# Default Wave 11 base is the verified 256 MiB champion V26_J3 (0.98640 Mix BPB, 0 inference cost)
ARM_SPECS: dict[str, tuple[str, ...]] = {
    "V25_Base": (),
    "V26_J3": ("j3",),
    # Individual Neon Z1-Z5 on top of V26_J3
    "Z1_SemResurrect": ("j3", "z1"),
    "Z2_DepthNormEngram": ("j3", "z2"),
    "Z3_IsoTiedEmb": ("j3", "z3"),
    "Z4_SpectralGQADiff": ("j3", "z4"),
    "Z5_SharedBoostRouter": ("j3", "z5"),
    "Z_Stack": ("j3", "z1", "z2", "z3", "z4", "z5"),
    # Individual Opus W1-W5 on top of V26_J3
    "W1_SemRecycle": ("j3", "w1"),
    "W2_WriteCeiling": ("j3", "w2"),
    "W3_BigramDensity": ("j3", "w3"),
    "W4_MoEDepthShift": ("j3", "w4"),
    "W5_DenseTilt": ("j3", "w5"),
    "W_Stack": ("j3", "w1", "w2", "w3", "w4", "w5"),
    # Individual Hydrogen D1-D5 (zero inference cost) on top of V26_J3
    "D1_SoftCenterSinkhorn": ("j3", "d1"),
    "D2_BoundedControlTaper": ("j3", "d2"),
    "D3_MonotonicPolishSWA": ("j3", "d3"),
    "D4_ZeroSyncZClip": ("j3", "d4"),
    "D5_SubspaceBalance": ("j3", "d5"),
    "D_Stack": ("j3", "d1", "d2", "d3", "d4", "d5"),
    # Combined cross-team flagship super-stacks
    "ZW_SemAlive": ("j3", "z1", "z2", "z3", "z4", "z5", "w2", "w3", "w4", "w5"),
    "ZW_SemRecycle": ("j3", "w1", "w2", "w3", "w4", "w5", "z2", "z3", "z4", "z5"),
    "ZWD_SemAlive": ("j3", "z1", "z2", "z3", "z4", "z5", "w2", "w3", "w4", "w5", "d1", "d2", "d3", "d4", "d5"),
    "ZWD_SemRecycle": ("j3", "w1", "w2", "w3", "w4", "w5", "z2", "z3", "z4", "z5", "d1", "d2", "d3", "d4", "d5"),
}

ALIASES: dict[str, str] = {
    "V25": "V25_Base",
    "J3": "V26_J3",
    "Z1": "Z1_SemResurrect",
    "Z2": "Z2_DepthNormEngram",
    "Z3": "Z3_IsoTiedEmb",
    "Z4": "Z4_SpectralGQADiff",
    "Z5": "Z5_SharedBoostRouter",
    "Z": "Z_Stack",
    "W1": "W1_SemRecycle",
    "W2": "W2_WriteCeiling",
    "W3": "W3_BigramDensity",
    "W4": "W4_MoEDepthShift",
    "W5": "W5_DenseTilt",
    "W": "W_Stack",
    "D1": "D1_SoftCenterSinkhorn",
    "D2": "D2_BoundedControlTaper",
    "D3": "D3_MonotonicPolishSWA",
    "D4": "D4_ZeroSyncZClip",
    "D5": "D5_SubspaceBalance",
    "D": "D_Stack",
}
ALIASES.update({name: name for name in ARM_SPECS})


def resolve_v27_arm(token: str) -> tuple[str, frozenset[str]]:
    # Round-trip canonical result keys through the same flag validation as CUSTOM.
    if token.startswith("V27_") and token not in ALIASES:
        resolved = resolve_v27_arm("CUSTOM:" + token[4:].replace("_", "+"))
        if resolved[0] != token:
            raise ValueError(f"noncanonical result key: {token!r}")
        return resolved
    if token in ALIASES:
        canon = ALIASES[token]
        flags = frozenset(ARM_SPECS[canon])
    elif token.upper().startswith("CUSTOM:"):
        raw = token.split(":", 1)[1].strip()
        parts = [p.strip().lower() for p in raw.replace(",", "+").split("+") if p.strip()]
        if not parts:
            raise ValueError(f"empty CUSTOM v2.7 spec: {token!r}")
        unknown = [p for p in parts if p not in ALL_FLAG_SET]
        if unknown:
            raise ValueError(f"unknown v2.7 flags in {token!r}: {unknown}")
        ordered = tuple(f for f in ALL_FLAGS if f in parts)
        canon = "V27_" + "_".join(f.upper() for f in ordered)
        flags = frozenset(ordered)
    else:
        raise ValueError(f"unknown Kora v2.7 arm token: {token!r}")
    if "p2" in flags and "q2" in flags:
        raise ValueError("p2 and q2 are mutually exclusive")
    if "w1" in flags and ("z1" in flags or "q1" in flags):
        raise ValueError("w1 (SemRecycle) is mutually exclusive with z1/q1 (SharedSemBank)")
    if "q1" in flags and "z1" in flags:
        raise ValueError("q1 and z1 are mutually exclusive")
    if "q3" in flags and "z2" in flags:
        raise ValueError("q3 and z2 are mutually exclusive")
    if "q5" in flags and "z4" in flags:
        raise ValueError("q5 and z4 are mutually exclusive")
    if "p1" in flags and "w3" in flags:
        raise ValueError("p1 and w3 both redefine table-1 hash keys")
    return canon, flags


# ---------------------------------------------------------------------------
# Z1: Anti-Death Per-Head Gated & Depth-Matched SharedSemBank
# ---------------------------------------------------------------------------

class Z1Semantic(v11_semantic.Semantic):
    """Resurrects SharedSemBank with per-head RMSNorm, soft-capped anti-death gate, and rms(h)-matched residual."""

    def __init__(self, c, mode):
        super().__init__(c, mode)
        h, v, k = c.sem_heads, c.sem_value, c.sem_key
        del self.read, self.gate
        self.read_w = nn.Parameter(torch.ones(h, v))
        self.gate_ctx = v11_core.Linear(c.d, 1, bias=False)
        self.gate_q = nn.Parameter(torch.empty(h, 2 * k))
        self.gate_r = nn.Parameter(torch.empty(h, v))
        self.w_match = nn.Parameter(torch.full((h,), 0.5))
        self.w_sharp = nn.Parameter(torch.full((h,), 0.5))
        self.gate_b = nn.Parameter(torch.zeros(h))
        self.res_scale = nn.Parameter(torch.tensor(-2.40))
        for p in (self.gate_ctx.weight, self.gate_q, self.gate_r):
            nn.init.normal_(p, std=0.01)

    def scores_ab(self, z, bank):
        c = self.c
        q = self.query(z).reshape(-1, c.sem_heads, 2, c.sem_key).transpose(0, 1)
        a, b = F.normalize(q, dim=-1, eps=1e-8).unbind(2)
        tau = self.log_tau.clamp(math.log(2.0), math.log(32.0)).exp()[:, None, None]
        left = v11_core.tile_bmm(self, a, F.normalize(bank.k1, dim=-1).mT) * tau
        right = v11_core.tile_bmm(self, b, F.normalize(bank.k2, dim=-1).mT) * tau
        pair = F.normalize(torch.cat((a[..., :8], b[..., :8]), -1), dim=-1)
        d = v11_core.tile_bmm(self, pair, F.normalize(bank.u, dim=-1).mT)
        q_ab = torch.cat((a, b), dim=-1)
        return left, right, d - d.mean(-1, keepdim=True), q_ab

    def select_raw(self, left, right, term, replay=None, layer=None):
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
            ranked = shortlist_scores + self.bonus(term, i, j)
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
        raw = left.gather(-1, i) + right.gather(-1, j) + self.bonus(term, i, j)
        return i * n + j, raw.softmax(-1), raw

    def _epilogue(self, h, z, q_bt, r_raw, prob, raw, idx, info):
        r_h = (r_raw / r_raw.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()) * self.read_w
        tau = self.log_tau.detach().clamp(math.log(2.0), math.log(32.0)).exp()
        match_h = (raw.detach().amax(-1) / (2.0 * tau + 0.5)).clamp(-1.0, 1.0)
        ent_h = -(prob.detach() * prob.detach().clamp_min(1e-7).log()).sum(-1) / math.log(float(self.top))
        sharp_h = (1.0 - ent_h).clamp(0.0, 1.0)
        logit_h = (
            self.gate_ctx(z).float()
            + (q_bt * self.gate_q).sum(-1)
            + (r_h * self.gate_r).sum(-1)
            + self.w_match * match_h
            + self.w_sharp * sharp_h
            + self.gate_b
        )
        g_h = v11_core.gate_sigmoid(self, 3.5 * torch.tanh(logit_h / 3.5))
        y_raw = self.out((g_h.unsqueeze(-1) * r_h).flatten(-2).to(h.dtype)).float()
        y_norm = y_raw / y_raw.pow(2).mean(-1, keepdim=True).add(1e-4).sqrt()
        h_rms = h.detach().float().pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
        alpha = 0.30 * torch.sigmoid(self.res_scale)
        weights = prob.detach()
        if self.training:
            idx, perm = idx.sort(dim=-1)
            weights = weights.gather(-1, perm)
        info.update(
            slots=idx,
            probs=weights,
            gate=g_h.mean(-1).detach(),
            gate_heads=g_h.detach(),
            res_alpha=alpha.detach(),
        )
        return h + (h_rms * alpha * y_norm).to(h.dtype)

    def forward(self, h, info, bank, replay=None, layer=None, dynamic=None, ids=None, cache=None):
        with torch.autocast(h.device.type, enabled=False):
            z = self.pre(h.float())
            left, right, term, q_ab = self.scores_ab(z, bank)
            ids_s, prob_s, raw_s = self.select_raw(left, right, term, replay, layer)
            b, t = h.shape[:2]
            shape = (b, t, self.c.sem_heads, self.top)
            idx = ids_s.transpose(0, 1).reshape(shape)
            prob = prob_s.transpose(0, 1).reshape(shape)
            raw = raw_s.transpose(0, 1).reshape(shape)
            q_bt = q_ab.transpose(0, 1).reshape(b, t, self.c.sem_heads, 2 * self.c.sem_key)
        v = bank.values(idx + self.offset)
        r_raw = (v * prob[..., None]).sum(-2).float()
        return self._epilogue(h, z, q_bt, r_raw, prob, raw, idx, info)


# ---------------------------------------------------------------------------
# Z2: Scale-Balanced Soft-Capped Static Engram & W3: BigramDensity Hash Forward
# ---------------------------------------------------------------------------

def _z2_inject(self, h, mem, index):
    m_f = mem.float()
    active = (m_f.detach().abs().amax(-1, keepdim=True) > 0).float()
    m_s = m_f.unflatten(-1, (8, m_f.size(-1) // 8))
    m_hat = m_s / m_s.pow(2).mean(-1, keepdim=True).add(1e-4).sqrt()
    w_s = torch.exp(0.6 * torch.tanh(self.slice_log_w[index].float())).view(1, 1, 8, 1)
    m_tilde = (m_hat * w_s).flatten(-2)
    h_f = h.float()
    h_rms = h_f.detach().pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
    raw_logit = self.gates[index](torch.cat((h_f / h_rms, m_hat.flatten(-2)), -1).to(h.dtype)).float()
    gate = v11_core.gate_sigmoid(self, 4.0 * torch.tanh(raw_logit / 4.0))
    y_raw = self.out[index](m_tilde.to(h.dtype)).float()
    y_norm = y_raw / y_raw.pow(2).mean(-1, keepdim=True).add(1e-4).sqrt()
    alpha = 0.60 * torch.sigmoid(self.site_scale[index].float())
    return h + (active * h_rms * alpha * gate * y_norm).to(h.dtype)


def _w3_memory_forward(self, a, b, z, draw=None):
    """W3_BigramDensity: table 0 unchanged (3x bigram + skip); table 1 re-keyed to 4x exact bigram."""
    bi_in = torch.stack((b, z), -1)
    skip2_in = torch.stack((a, z), -1)
    idx0 = torch.stack(
        [
            v25_arms.hash_ngram_seeded(skip2_in if slot == 3 else bi_in, self.c.bi, s, m, mx) + slot * self.c.bi
            for s, m, mx, slot in v25_arms._HASH_SPEC_0
        ],
        dim=-1,
    )
    idx1 = torch.stack(
        [
            v25_arms.hash_ngram_seeded(bi_in, self.c.tri, s, m, mx) + slot * self.c.tri
            for s, m, mx, slot in v25_arms._HASH_SPEC_1
        ],
        dim=-1,
    )
    mem = torch.cat(
        (self.tables[0](idx0).flatten(-2), self.tables[1](idx1).flatten(-2)),
        dim=-1,
    )
    if self.training and self.c.dropout:
        draw = torch.rand(len(z), 1, 1, device=z.device) if draw is None else draw
        mem = mem * (draw >= getattr(self, "drop_buf", self.c.dropout))
    return mem


# ---------------------------------------------------------------------------
# W2: Attention mHC2 Write Ceiling (2 -> 4, value- & slope-matched at z=0)
# ---------------------------------------------------------------------------

class CappedHyperConnection(v11_frontier.HyperConnection):
    """W2_WriteCeiling: generalizes mHC2 write cap with exact z=0 value and slope match."""

    def __init__(self, d: int, cap: float = 4.0):
        super().__init__(d)
        self.cap = float(cap)
        if self.cap == 2.0:
            self.k = (1.0, 1.0)
            self.b = (0.2, -0.2)
        else:
            s = [1.0 / (1.0 + math.exp(-c)) for c in (0.2, -0.2)]
            sb = [2.0 * si / self.cap for si in s]
            self.k = tuple((1.0 - si) / (1.0 - bi) for si, bi in zip(s, sb, strict=True))
            self.b = tuple(math.log(bi / (1.0 - bi)) for bi in sb)

    def forward(self, streams):
        z = streams.flatten(-2)
        logits = self.proj(F.rms_norm(z, (z.size(-1),), eps=1e-5)).float()
        mixing, read, write0, write1 = logits.split(1, -1)
        p = v11_core.gate_sigmoid(self, mixing + 3.0)
        a = v11_core.gate_sigmoid(self, read)
        w0 = self.cap * v11_core.gate_sigmoid(self, self.k[0] * write0 + self.b[0])
        w1 = self.cap * v11_core.gate_sigmoid(self, self.k[1] * write1 + self.b[1])
        x0, x1 = streams.unbind(-2)
        return a * x0 + (1.0 - a) * x1, (p, w0, w1)


# ---------------------------------------------------------------------------
# Z3: Rank-1 Cone Decoupler & Spherical Norm-Preserving Rank-8 Input Adapter
# ---------------------------------------------------------------------------

class Z3EmbAdapter(nn.Module):
    """Decouples tied output z_loss frequency cone from L0 input embeddings without touching LM head."""

    def __init__(self, d: int, rank: int = 8):
        super().__init__()
        self.d = d
        self.rank = rank
        self.emb_cone_logit = nn.Parameter(torch.tensor(0.0))
        self.u_proj = nn.Parameter(torch.empty(rank, d))
        self.v_proj = nn.Parameter(torch.empty(rank, d))
        self.gain = nn.Parameter(torch.zeros(rank))
        q, _ = torch.linalg.qr(torch.randn(d, 2 * rank))
        with torch.no_grad():
            self.u_proj.copy_(q[:, :rank].T)
            self.v_proj.copy_(q[:, rank : 2 * rank].T)

    def forward(self, x, ids, emb_weight):
        x_f = x.float()
        u_mean = F.normalize(emb_weight[: v11_core.V].detach().float().mean(dim=0), dim=0, eps=1e-8)
        non_bos = (ids != v11_core.BOS).unsqueeze(-1).float()
        x0 = x_f - (torch.sigmoid(self.emb_cone_logit.float()) * non_bos) * (
            (x_f * u_mean).sum(-1, keepdim=True) * u_mean
        )
        u_hat = F.normalize(self.u_proj.float(), dim=-1, eps=1e-6)
        v_hat = F.normalize(self.v_proj.float(), dim=-1, eps=1e-6)
        coeff = F.linear(x0, u_hat) * (0.5 * torch.tanh(self.gain.float()))
        x_cand = x0 + F.linear(coeff, v_hat.T)
        scale = x0.pow(2).sum(-1, keepdim=True).add(1e-8).sqrt() / x_cand.pow(2).sum(-1, keepdim=True).add(1e-8).sqrt()
        return (x_cand * scale).to(x.dtype)


# ---------------------------------------------------------------------------
# Z4: RoPE-Commuting 4-Band Query Tuning + Gershgorin GQA Sibling Decorrelator
# ---------------------------------------------------------------------------

def apply_z4_query_bands(layer, q_bthd: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    b, t, h, dh = q_bthd.shape
    u_band = torch.tanh(layer.band_proj(z).float())
    band_mod = F.linear(u_band, layer.band_delta.float().view(-1, 2)).view(b, t, h, 4)
    band_scale = torch.exp(0.65 * torch.tanh(layer.band_beta.float() + band_mod))
    out = q_bthd.float().view(b, t, h, 2, 4, dh // 8) * band_scale[:, :, :, None, :, None]
    return out.view_as(q_bthd).to(q_bthd.dtype)


def apply_z4_sibling_decorr(layer, a_bthd: torch.Tensor) -> torch.Tensor:
    b, t, h, dh = a_bthd.shape
    kv = layer.c.kv
    rep = h // kv
    a_g = a_bthd.float().view(b, t, kv, rep, dh)
    sib_mean = (a_g.sum(dim=3, keepdim=True) - a_g) / float(rep - 1)
    psi = (0.5 * torch.tanh(layer.sib_mix.float())).view(1, 1, kv, rep, 1)
    return (a_g - psi * sib_mean).view(b, t, h, dh).to(a_bthd.dtype)


def _z4_attention(self, z, rope, allowed, cache, i, value0, route):
    c = self.c
    q = self.q(z).unflatten(-1, (c.heads, c.head))
    k, v = self.kv(z).unflatten(-1, (2, c.kv, c.head)).unbind(2)
    q_rot = self.rotate(self.qn(q).to(v.dtype), rope)
    q_rot = apply_z4_query_bands(self, q_rot, z)
    q = q_rot.transpose(1, 2)
    k = self.rotate(self.kn(k).to(v.dtype), rope).transpose(1, 2)
    v = v.transpose(1, 2)
    if i == 0:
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
        k, v = cache.store(i, k, v)
    elif v11_core.rounded_reference(self, z):
        k, v = k.bfloat16().float(), v.bfloat16().float()
    if isinstance(allowed, v11_core.FlexDocuments):
        a = allowed.attend(q, k, v)
    else:
        a = v11_core.tile_attention(
            q,
            k,
            v,
            is_causal=allowed is None,
            attn_mask=None if allowed is None else allowed[:, None],
            training=self.training,
        )
    return a.transpose(1, 2), value0


def _z4_block_forward(self, x, rope, allowed, cache, i, value0, route, rel, *, trial=False):
    h, c1 = self.hc[0](x)
    z = self.canon[0](self.pre(h), rel, cache, i, 0)
    a, value0 = self.attention(z, rope, allowed, cache, i, value0, route)
    a = a * v11_core.gate_sigmoid(self, self.output_gate(z)).unsqueeze(-1)
    a = apply_z4_sibling_decorr(self, a)
    x = self.hc[0].write(x, c1, self.out(a.flatten(2)))
    h, c2 = self.hc[1](x)
    z = self.canon[1](self.post(h), rel, cache, i, 1)
    delta, info = self.mlp(z), None
    if self.experts is not None:
        delta, info = self.experts(z, delta, trial=trial)
    return self.hc[1].write(x, c2, delta), value0, info


# ---------------------------------------------------------------------------
# Z5: Shared-FFN Nonlinear Residual Boosting for MoE Routing
# ---------------------------------------------------------------------------

def _z5_experts_forward(self, z, shared, *, trial=False):
    shape, d = z.shape[:-1], z.size(-1)
    x = z.reshape(-1, d)
    sh_hat = F.rms_norm(shared.detach().float(), (d,), eps=1e-5)
    z_route = (z.float() + (0.5 * torch.tanh(self.router_boost.float())) * sh_hat).to(z.dtype)
    x_route = z_route.reshape(-1, d)
    reference = (
        not self.training
        and not torch.is_grad_enabled()
        and not z.is_cuda
        and x_route.dtype == torch.float32
    )
    ids, prob, margin = v11_moe.selection(x_route, self.router.weight, self.bias, reference=reference)
    path, cap = self.path, self.capacity
    if path == "grouped" and not (z.is_cuda and torch.is_autocast_enabled("cuda")):
        path = "exact"
    if path == "padded" and not self.training and cap is not None:
        cap = None if not z.is_cuda else min(len(x), max(1, math.ceil(len(x) / 4)))
    values, counts, overflow, work = v11_moe.dispatch(
        x, ids, self.up, self.down, path, capacity=cap, trial=trial, reference=reference
    )
    routed = (v11_moe.TOP_K * (prob.unsqueeze(-1) * values.float()).sum(1)).reshape(*shape, d)
    shared_f = shared.float()
    result = shared_f + routed
    with torch.no_grad():
        details = dict(
            ids=ids.view(*shape, v11_moe.TOP_K),
            probs=prob.detach().view(*shape, v11_moe.TOP_K),
            margin=margin.view(*shape),
            counts=counts,
            overflow=overflow,
            work=work,
            shared_ms=shared_f.detach().square().mean(-1),
            routed_ms=routed.detach().square().mean(-1),
        )
    return result, details


# ---------------------------------------------------------------------------
# Unified Kora v2.7 Model Features & Builder
# ---------------------------------------------------------------------------

def _v27_model_features(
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
    flags = self.v27_flags
    if cache is not None:
        cache.make_room(ids)
    if "p1" in flags:
        c3, a, b = v26_arms.history_ids_3(ids, cache)
    else:
        c3 = None
        a, b = v11_core.history_ids(ids, cache)
    rel, allowed = (
        prepared
        if prepared is not None
        else v11_core.masks(ids, cache, isolated, None if cache is not None else self.pack_documents)
    )
    rope = tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())
    x = self.emb(ids)
    if "z3" in flags:
        x = self.emb_adapter(x, ids, self.emb.weight)

    if "p1" in flags:
        mem = self.memory(a, b, ids, None if draws is None else draws[0], c3=c3)
    else:
        mem = self.memory(a, b, ids, None if draws is None else draws[0])

    replay = None
    if (
        not self.training
        and (stable_decode or cache is not None)
        and len(ids) == 1
        and ids.size(1) < self.c.context
        and not addresses_only
        and len(self.semantic) > 0
        and not torch.compiler.is_compiling()
    ):
        replay = v11_core.PrefixRouting(self, ids, cache)

    info = dict(semantic={}, depth={}, moe={}, address_replays=0)
    value0 = bank = None
    x = v11_frontier.seed_streams(x, self.streams)

    for i, block in enumerate(self.layers):
        h = v11_frontier.read_streams(x)
        before = h
        if i % self.c.depth_stride == 0:
            anchor = F.rms_norm(h.float(), (self.c.d,), eps=1e-5).unsqueeze(-2)
            bank = anchor if bank is None else torch.cat((bank, anchor), -2)
        route = None
        if i:
            route = self.depth[str(i)]
            h, info["depth"][str(i)] = route(h, bank)
        if i in self.c.static_layers:
            h = self.memory.inject(h, mem, self.c.static_layers.index(i))
        if str(i) in self.semantic:
            detail = {}
            h = self.semantic[str(i)](h, detail, self.bank, replay, str(i), None, ids, cache)
            info["semantic"][str(i)] = detail
            if addresses_only and i == self.c.readers[-1]:
                return None, info
        x = x + (h - before).unsqueeze(-2)
        x, value0, details = block(x, rope, allowed, cache, i, value0, route, rel, trial=trial)
        if details is not None:
            info["moe"][str(i)] = details

    if addresses_only:
        return None, info

    x0, x1 = x.unbind(-2)
    h_fin = self.backout_beta * x0 + (1.0 - self.backout_beta) * x1
    rms = h_fin.float().square().mean(-1, keepdim=True).add(1e-5).sqrt()
    h_lm = self.final(h_fin - rms * (self.backout_lam.view(1, 1, 3, 1) * bank[..., 1:4, :]).sum(-2))
    h_ptr = h_lm
    info["pointer"] = self.pointer(h_ptr, ids, a, b, allowed, cache, None if draws is None else draws[1])
    if "h_delta" in info["pointer"]:
        h_lm = h_lm + info["pointer"]["h_delta"]
    if cache is not None:
        cache.pos += ids.size(1)
    if replay is not None:
        info["address_replays"] = int(getattr(replay, "calls", 0))
    return h_lm, info


def build_v27_model(
    arm_token: str,
    seed: int = SEED,
    *,
    tokenizer_path: str | Path | None = None,
    w2_cap: float = 4.0,
) -> v11_models.Model:
    """Build any Kora v2.7 arm cleanly on top of v2.6 / v2.5 with exact zero param/KV delta."""
    canon, flags = resolve_v27_arm(arm_token)
    v26_sub = tuple(f for f in v26_arms.V26_FLAGS if f in flags)
    v26_tok = "V25_Base" if not v26_sub else ("CUSTOM:" + "+".join(v26_sub))
    m = v26_arms.build_v26_model(v26_tok, seed=seed, tokenizer_path=tokenizer_path)
    m.arena_name = canon
    m.v27_flags = flags
    m.v26_flags = frozenset(v26_sub)

    # 1. W4: MoEDepthShift (move sites L2..L9 -> L4..L11 BEFORE computing FFN widths!)
    width_delta: dict[int, int] = {}
    if "w4" in flags:
        m.sites = (4, 5, 6, 7, 8, 9, 10, 11)
        for i in (2, 3):
            m.layers[i].experts = None
            width_delta[i] = width_delta.get(i, 0) + 1152
        for i in (10, 11):
            width_delta[i] = width_delta.get(i, 0) - 1152

    # 2. Additive FFN width deltas across W1, W5, Z3, Z4, Z5
    if "w5" in flags:
        for i in (0, 1):
            width_delta[i] = width_delta.get(i, 0) - 512
        for i in (10, 11):
            width_delta[i] = width_delta.get(i, 0) + 512
    if "w1" in flags:
        width_delta[10] = width_delta.get(10, 0) + 416
        width_delta[11] = width_delta.get(11, 0) + 414
    if "z3" in flags:
        width_delta[6] = width_delta.get(6, 0) - 8
    if "z4" in flags:
        for i in (2, 3, 4, 5):
            width_delta[i] = width_delta.get(i, 0) - 2
        for i in (6, 8, 9, 10, 11):
            width_delta[i] = width_delta.get(i, 0) - 1
    if "z5" in flags:
        for i in m.sites[:4]:
            width_delta[i] = width_delta.get(i, 0) - 1

    # Instantiate new experts on L10/L11 for W4 with exact FrontierBlock scaling
    if "w4" in flags:
        for i in (10, 11):
            blk = m.layers[i]
            final_ff = blk.c.ff + width_delta.get(i, 0)
            scale = math.sqrt(2304.0 / (final_ff + v11_moe.TOP_K * m.routed_width))
            std = 0.02 / math.sqrt(2 * m.c.layers) * scale
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((seed + 97050 + i) % 2**63)
                blk.experts = v11_moe.RoutedExperts(m.c.d, m.routed_width, std)

    # Apply final FFN width changes (exact FrontierBlock scale for both dense and MoE)
    for layer_i, delta in sorted(width_delta.items()):
        if delta == 0:
            continue
        blk = m.layers[layer_i]
        new_ff = blk.c.ff + delta
        if new_ff <= 0:
            raise ValueError(f"FFN width underflow at layer {layer_i}: {new_ff}")
        v26_arms._reinit_ffn(blk, new_ff, (seed + 97100 + layer_i) % 2**63)

    # 3. W1: SemRecycle (delete SharedSemBank + widen table 0 to 4 * 81,320)
    if "w1" in flags:
        m.c = replace(m.c, readers=(), bi=W1_BI_MOD)
        m.semantic = nn.ModuleDict()
        if hasattr(m, "bank"):
            del m.bank
        m.sem_heads_eff = 0
        m.memory.c = m.c
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((seed + 97150) % 2**63)
            new_t0 = nn.Embedding(4 * W1_BI_MOD, m.c.mem // 4)
            nn.init.normal_(new_t0.weight, std=0.02)
        m.memory.tables[0] = new_t0

    # 4. Z1: SemResurrect (preserve exact pre/query/log_tau/out initial weights!)
    if "z1" in flags:
        new_sem = nn.ModuleDict()
        for r_key, old_r in m.semantic.items():
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((seed + 97200 + int(r_key)) % 2**63)
                zr = Z1Semantic(m.c, "xor")
            with torch.no_grad():
                zr.pre.load_state_dict(old_r.pre.state_dict())
                zr.query.load_state_dict(old_r.query.state_dict())
                zr.log_tau.copy_(old_r.log_tau)
                zr.out.load_state_dict(old_r.out.state_dict())
            new_sem[r_key] = zr
        m.semantic = new_sem

    # 5. W3: BigramDensity (re-key table-1 slots to exact bigram)
    if "w3" in flags:
        m.memory.forward = types.MethodType(_w3_memory_forward, m.memory)

    # 6. Z2: DepthNormEngram (+18 scalars, zero FFN trim)
    if "z2" in flags:
        m.memory.slice_log_w = nn.Parameter(torch.zeros(len(m.c.static_layers), 8))
        m.memory.site_scale = nn.Parameter(torch.tensor([0.0, -1.73], dtype=torch.float32))
        m.memory.inject = types.MethodType(_z2_inject, m.memory)

    # 7. W2: WriteCeiling (attention branch hc[0] cap 2 -> w2_cap, exact proj weight copy)
    if "w2" in flags:
        for blk in m.layers:
            old_hc = blk.hc[0]
            new_hc = CappedHyperConnection(m.c.d, cap=w2_cap)
            with torch.no_grad():
                new_hc.proj.weight.copy_(old_hc.proj.weight)
            blk.hc[0] = new_hc

    # 8. Z3: IsoTiedEmb (L0 input adapter only; _LinearCE untouched!)
    if "z3" in flags:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((seed + 97300) % 2**63)
            m.emb_adapter = Z3EmbAdapter(m.c.d, rank=8)

    # 9. Z4: SpectralGQADiff (step-0 neutral 4-band query scaling + Gershgorin GQA sibling decorrelator)
    if "z4" in flags:
        for layer_i, blk in enumerate(m.layers):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((seed + 97400 + layer_i) % 2**63)
                blk.band_proj = v11_core.Linear(m.c.d, 2, bias=False)
                blk.band_beta = nn.Parameter(torch.zeros(m.c.heads, 4))
                blk.band_delta = nn.Parameter(torch.zeros(m.c.heads, 4, 2))
                blk.sib_mix = nn.Parameter(torch.zeros(m.c.heads))
            blk.attention = types.MethodType(_z4_attention, blk)
            blk.forward = types.MethodType(_z4_block_forward, blk)

    # 10. Z5: SharedBoostRouter (step-0 neutral boosting router on all active MoE sites)
    if "z5" in flags:
        for i in m.sites:
            exp = m.layers[i].experts
            exp.router_boost = nn.Parameter(torch.zeros(m.c.d))
            exp.forward = types.MethodType(_z5_experts_forward, exp)

    # 11. Exact additive FoldedNorm scalar compensation across dense layers
    def _cur_fold(blk) -> int:
        return int(getattr(blk.post, "folded", 0))

    delta_folds = {
        0: 402 if "z1" in flags else 0,
        1: 402 if "z1" in flags else 0,
        10: (-15 if "w1" in flags else 0) + (224 if "z4" in flags else 0),
        11: (18 if "z2" in flags else 0) + (9 if "z3" in flags else 0),
    }
    for layer_i, df in delta_folds.items():
        if df != 0:
            total = _cur_fold(m.layers[layer_i]) + df
            if total == 0:
                # Unfold completely back to standard RMSNorm
                old = m.layers[layer_i].post
                full = torch.ones(m.c.d, dtype=old.weight.dtype)
                full[: len(old.weight)] = old.weight.detach()
                rn = v11_core.norm(m.c.d)
                with torch.no_grad():
                    rn.weight.copy_(full)
                m.layers[layer_i].post = rn
            elif 0 < total < m.c.d:
                v26_arms._apply_exact_folded_norm(m.layers[layer_i], total)
            else:
                raise ValueError(f"FoldedNorm out of range at L{layer_i}: {total}")

    # 12. Bind unified v2.7 features and J2 bias_rate hooks
    m.features = types.MethodType(_v27_model_features, m)
    v26_arms._patch_bias_rate_commit(m)
    m.cache_dtype = m.cache_dtype
    m.configure_dispatch("tiled")
    return m


def v27_diagnostics(model: v11_models.Model) -> dict:
    diag = v26_arms.v26_diagnostics(model)
    flags = getattr(model, "v27_flags", frozenset())
    diag["v27_flags"] = sorted(flags)
    diag["sites"] = list(model.sites)
    diag["widths"] = [blk.c.ff for blk in model.layers]
    diag["engram_bi_mod"] = int(model.c.bi)
    if "z1" in flags:
        z1_d = {}
        for k, r in model.semantic.items():
            alpha = float((0.30 * torch.sigmoid(r.res_scale.detach().float())).item())
            z1_d[k] = dict(
                res_alpha=round(alpha, 5),
                gate_b=[round(float(v), 4) for v in r.gate_b.detach().cpu().tolist()],
                w_match=[round(float(v), 4) for v in r.w_match.detach().cpu().tolist()],
                w_sharp=[round(float(v), 4) for v in r.w_sharp.detach().cpu().tolist()],
                read_w_mean=round(float(r.read_w.detach().float().mean().item()), 4),
            )
        diag["z1_sem"] = z1_d
    if "z2" in flags:
        sw = torch.exp(0.6 * torch.tanh(model.memory.slice_log_w.detach().float())).cpu().tolist()
        al = (0.60 * torch.sigmoid(model.memory.site_scale.detach().float())).cpu().tolist()
        diag["z2_engram"] = dict(
            site_alpha=[round(float(v), 5) for v in al],
            slice_w=[[round(float(x), 4) for x in row] for row in sw],
        )
    if "z3" in flags:
        ad = model.emb_adapter
        rho = float(torch.sigmoid(ad.emb_cone_logit.detach().float()).item())
        gains = (0.5 * torch.tanh(ad.gain.detach().float())).cpu().tolist()
        with torch.no_grad():
            e = model.emb.weight[: v11_core.V].detach().float()
            u = F.normalize(e.mean(dim=0), dim=0, eps=1e-8)
            e0 = e - rho * ((e @ u).unsqueeze(-1) * u)
            u_hat = F.normalize(ad.u_proj.detach().float(), dim=-1, eps=1e-6)
            v_hat = F.normalize(ad.v_proj.detach().float(), dim=-1, eps=1e-6)
            ec = e0 + (e0 @ u_hat.T * (0.5 * torch.tanh(ad.gain.detach().float()))) @ v_hat
            ec = ec * (e0.pow(2).sum(-1, keepdim=True).add(1e-8).sqrt() / ec.pow(2).sum(-1, keepdim=True).add(1e-8).sqrt())
            s2 = torch.linalg.svdvals(ec).square()
            pr_out = float((s2.sum().square() / s2.square().sum().clamp_min(1e-12)).item())
        diag["z3_emb"] = dict(
            rho=round(rho, 5),
            gains=[round(float(v), 4) for v in gains],
            pr_l0_out=round(pr_out, 2),
        )
    if "z4" in flags:
        b_min, b_max, psi_max = 10.0, 0.0, 0.0
        psi_by_layer = {}
        for idx, blk in enumerate(model.layers):
            bs = torch.exp(0.65 * torch.tanh(blk.band_beta.detach().float()))
            b_min = min(b_min, float(bs.min().item()))
            b_max = max(b_max, float(bs.max().item()))
            psi = 0.5 * torch.tanh(blk.sib_mix.detach().float())
            psi_max = max(psi_max, float(psi.abs().max().item()))
            psi_by_layer[str(idx)] = round(float(psi.mean().item()), 4)
        diag["z4_attn"] = dict(
            band_beta_scale_range=[round(b_min, 4), round(b_max, 4)],
            psi_max_abs=round(psi_max, 4),
            psi_mean_by_layer=psi_by_layer,
        )
    if "z5" in flags:
        rb = {}
        for i in model.sites:
            g = 0.5 * torch.tanh(model.layers[i].experts.router_boost.detach().float())
            rb[str(i)] = dict(mean_abs=round(float(g.abs().mean().item()), 4), max_abs=round(float(g.abs().max().item()), 4))
        diag["z5_router"] = rb
    if "w2" in flags:
        diag["w2_cap"] = float(model.layers[0].hc[0].cap)
    return diag
