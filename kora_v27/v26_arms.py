"""Kora v2.6 Unified Local Challenger Suite (J1-J5 Dynamics + P1-P5 & Q1-Q5 Architecture).

Every arm builds cleanly on top of the verified Kora v2.5 champion
(`CUSTOM:c1+h2+h3+h5+n2+n4+g3`, 103,823,888 stored / 56,637,968 active /
119,826,562 matrix FLOPs / 12,582,912 + 262,144 B KV) with exact zero
stored/active/KV delta, non-positive matrix FLOP delta, and 0.0 causal &
cross-BOS leakage.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import types
import unicodedata
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_V25_DIR = Path(__file__).resolve().parent.parent / "kora_v25"
if str(_V25_DIR) not in sys.path:
    sys.path.insert(0, str(_V25_DIR))

import v11_cache  # noqa: E402
import v11_core  # noqa: E402
import v11_frontier  # noqa: E402
import v11_models  # noqa: E402
import v11_semantic  # noqa: E402
import v25_arms  # noqa: E402

SEED = 4829
V25_BASE_FLAGS = ("c1", "h2", "h3", "h5", "n2", "n4", "g3")

V26_FLAGS = (
    # Hydrogen zero-inference-cost dynamics (J1-J5)
    "j1",  # WakeTaperPhaseLR (25% hold -> 0.25@70% -> 0.08 + C1/H5 wakeup taper 10/8 -> 2.0)
    "j2",  # FullCooldownAnneal (H3+: dropout->0 by 95%, NorMuon mu 0.95->0.85, LR-coupled bias_rate, z_loss)
    "j3",  # TailPolishGatedSWA (85%->100% polish to 0.045 + final 2.5% CPU-offload gated SWA)
    "j4",  # SubtableDualPtrOpt ([4,N,16] lazy sparse Sinkhorn on N2 + (2,32,d) pointer NorMuon + N4/G3 control)
    "j5",  # AntiSpikeCopyAnchor (ZClip + tail valid-token scaling + copy-detached base anchor)
    # Opus 5.5 architecture (P1-P5)
    "p1",  # KappaGapEngram (2 canonical kappa heads + skip-3 replacing duplicate skip-2; 0 params/FLOPs)
    "p2",  # CopyBridge (direct zero-init Linear(64, d) ctx -> h_lm; L7 shared -32; mutually exclusive w/ q2)
    "p3",  # EngramRelay (static_layers=(1, 5); 0 params/FLOPs)
    "p4",  # CanonMatch (+4 scalars beta3/beta4 for same_k/two_k inside DualCopyDoc; L11 Fold(+4))
    "p5",  # PtrBackout (+5 scalars separate signed G3 readout for pointer; L11 Fold(+5))
    # Neon architecture (Q1-Q5)
    "q1",  # OctaSemTangent (8x64x16x32 OctaSemBank + Voronoi-tangent + 8 gates + tau LatinXOR; L8 -11, L0 Fold(361))
    "q2",  # CopyCtxReadout (RMS-normed gated copy_out NorMuon ctx -> h_lm; L2-L9 -4, L10 Fold(+6); mutex w/ p2)
    "q3",  # ContextKeyedEngram (8-slice cosine collision rejection + bilinear mod; L2-L8 -16, L9 -15, L1 Fold(30))
    "q4",  # GramSchmidtDepthRoute (signed Gram-Schmidt DepthRoute L1..11 + G3+; L11 Fold(+73))
    "q5",  # KroneckerAttnGate (RoPE/NoPE factorized GQA output gate; L0/1/8/9/10/11 -16, L2-L7 -17)
)
V26_FLAG_SET = frozenset(V26_FLAGS)

ARM_SPECS: dict[str, tuple[str, ...]] = {
    "V25_Base": (),
    # Single dynamics arms (Hydrogen J1-J5)
    "J1_WakeTaperPhaseLR": ("j1",),
    "J2_FullCooldownAnneal": ("j2",),
    "J3_TailPolishGatedSWA": ("j3",),
    "J4_SubtableDualPtrOpt": ("j4",),
    "J5_AntiSpikeCopyAnchor": ("j5",),
    "J_Stack": ("j1", "j2", "j3", "j4", "j5"),
    # Single Opus 5.5 architecture arms (P1-P5)
    "P1_KappaGapEngram": ("p1",),
    "P2_CopyBridge": ("p2",),
    "P3_EngramRelay": ("p3",),
    "P4_CanonMatch": ("p4",),
    "P5_PtrBackout": ("p5",),
    "P_Stack": ("p1", "p2", "p3", "p4", "p5"),
    # Single Neon architecture arms (Q1-Q5)
    "Q1_OctaSemTangent": ("q1",),
    "Q2_CopyCtxReadout": ("q2",),
    "Q3_ContextKeyedEngram": ("q3",),
    "Q4_GramSchmidtDepthRoute": ("q4",),
    "Q5_KroneckerAttnGate": ("q5",),
    "Q_Stack": ("q1", "q2", "q3", "q4", "q5"),
    # Combined flagship stacks
    "PQ_Core_P2": ("p1", "p2", "p3", "p4", "p5", "q1", "q4", "q5"),
    "PQ_Core_Q2": ("p1", "p3", "p4", "p5", "q1", "q2", "q4", "q5"),
    "V26_Grand_P2": ("j1", "j2", "j3", "j4", "j5", "p1", "p2", "p3", "p4", "p5", "q1", "q3", "q4", "q5"),
    "V26_Grand_Q2": ("j1", "j2", "j3", "j4", "j5", "p1", "p3", "p4", "p5", "q1", "q2", "q3", "q4", "q5"),
}

ALIASES: dict[str, str] = {
    "V25": "V25_Base",
    "F0_v25": "V25_Base",
    "J1": "J1_WakeTaperPhaseLR",
    "J2": "J2_FullCooldownAnneal",
    "J3": "J3_TailPolishGatedSWA",
    "J4": "J4_SubtableDualPtrOpt",
    "J5": "J5_AntiSpikeCopyAnchor",
    "J": "J_Stack",
    "P1": "P1_KappaGapEngram",
    "P2": "P2_CopyBridge",
    "P3": "P3_EngramRelay",
    "P4": "P4_CanonMatch",
    "P5": "P5_PtrBackout",
    "P": "P_Stack",
    "Q1": "Q1_OctaSemTangent",
    "Q2": "Q2_CopyCtxReadout",
    "Q3": "Q3_ContextKeyedEngram",
    "Q4": "Q4_GramSchmidtDepthRoute",
    "Q5": "Q5_KroneckerAttnGate",
    "Q": "Q_Stack",
}
ALIASES.update({name: name for name in ARM_SPECS})

_INV_SOFTPLUS_1 = math.log(math.e - 1.0)
_KAPPA_CACHE: dict[str, tuple[torch.Tensor, int, str]] = {}


def resolve_v26_arm(token: str) -> tuple[str, frozenset[str]]:
    # Round-trip canonical result keys through the same flag validation as CUSTOM.
    if token.startswith("V26_") and token not in ALIASES:
        resolved = resolve_v26_arm("CUSTOM:" + token[4:].replace("_", "+"))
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
            raise ValueError(f"empty CUSTOM v2.6 spec: {token!r}")
        unknown = [p for p in parts if p not in V26_FLAG_SET]
        if unknown:
            raise ValueError(f"unknown v2.6 flags in {token!r}: {unknown}")
        ordered = tuple(f for f in V26_FLAGS if f in parts)
        canon = "V26_" + "_".join(f.upper() for f in ordered)
        flags = frozenset(ordered)
    else:
        raise ValueError(f"unknown Kora v2.6 arm token: {token!r}")
    if "p2" in flags and "q2" in flags:
        raise ValueError("p2 (CopyBridge) and q2 (CopyCtxReadout) are mutually exclusive bridge variants")
    return canon, flags


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(x) for x in cs]))


def _canonical_key(token_bytes: bytes):
    try:
        s = token_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return ("raw", token_bytes)
    if s.strip() == "":
        return ("ws", s)
    if s.startswith(" "):
        s = s[1:]
    return ("txt", unicodedata.normalize("NFKC", s).casefold())


TOKENIZER_SHA = "ef2a71410598e0c363a5753f0e9a1699112c7d16ec752482e9b59baa7a948859"
KAPPA_SHA = "c02775c957957ac37803c90a10c47783e09190a295fde0ea35817206910bbfbc"


def find_arena_tokenizer(cache_dir: str | Path | None = None) -> Path:
    import v11_data

    root = Path(cache_dir) if cache_dir is not None else _V25_DIR.parent / "local_cache_v7"
    generation = v11_data.generation_paths(root, 256)
    if generation is None:
        raise ValueError(f"Missing {root / 'current_256.json'}. Supply --tokenizer FILE, "
                         "--cache-root DIR or --synthetic-kappa for a CPU-only structural test.")
    directory, _ = generation
    if directory.is_symlink():
        raise ValueError("refusing a redirected tokenizer generation")
    return directory / "tokenizer.json"


def build_kappa_table(tokenizer_path: str | Path | None = None, vocab_size: int = v11_core.V,
                      *, synthetic: bool = False) -> tuple[torch.Tensor, int, str]:
    """Return a checked Wave 10 map, or an explicit CPU-test fixture with one collision."""
    if vocab_size != v11_core.V:
        raise ValueError("Wave 10 requires the 16,384-token arena vocabulary")
    if synthetic:
        if tokenizer_path is not None:
            raise ValueError("choose either a real tokenizer or synthetic kappa")
        table = torch.arange(vocab_size + 2, dtype=torch.int32)
        table[11:vocab_size] -= 1  # IDs 10 and 11 share a class. Leave BOS/MISSING untouched.
        return table, vocab_size - 1, hashlib.sha256(table.numpy().tobytes()).hexdigest()
    path = find_arena_tokenizer() if tokenizer_path is None else Path(tokenizer_path)
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or redirected arena tokenizer {path}. Supply --tokenizer FILE.")
    payload = path.read_bytes()
    key = hashlib.sha256(payload).hexdigest()
    if key != TOKENIZER_SHA:
        raise ValueError(f"tokenizer SHA-256 mismatch for {path}: expected {TOKENIZER_SHA}, got {key}")
    if key in _KAPPA_CACHE:
        t, n_cls, sha = _KAPPA_CACHE[key]
        return t.clone(), n_cls, sha
    vocab = json.loads(payload)["model"]["vocab"]
    if len(vocab) != vocab_size:
        raise ValueError("unexpected arena tokenizer vocabulary size")
    id_to_tok = [None] * vocab_size
    for tok_str, idx in vocab.items():
        if 0 <= idx < vocab_size:
            id_to_tok[idx] = tok_str
    if any(x is None for x in id_to_tok):
        raise ValueError("incomplete vocabulary mapping in tokenizer.json")
    u2b = {v: k for k, v in _bytes_to_unicode().items()}
    classes: dict[tuple, int] = {}
    kappa = torch.empty(vocab_size + 2, dtype=torch.int32)
    for v in range(vocab_size):
        raw_bytes = bytes(u2b[ch] for ch in id_to_tok[v])
        kappa[v] = classes.setdefault(_canonical_key(raw_bytes), len(classes))
    kappa[v11_core.BOS] = v11_core.BOS
    kappa[v11_core.MISSING] = v11_core.MISSING
    sha = hashlib.sha256(kappa.numpy().tobytes()).hexdigest()
    if sha != KAPPA_SHA or len(classes) != 11742:
        raise ValueError(f"kappa SHA-256 or class count mismatch: {sha}, {len(classes)} classes")
    _KAPPA_CACHE[key] = (kappa.clone(), len(classes), sha)
    return kappa, len(classes), sha


def history_ids_3(ids: torch.Tensor, cache) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact causal (prev3, prev2, prev) with zero extra cache bytes and exact BOS boundaries."""
    if cache is None:
        seq = F.pad(ids, (3, 0), value=v11_core.MISSING)
    else:
        t = cache.pos
        cache.ids[:, t + 2 : t + 2 + ids.size(1)].copy_(ids)
        if t == 0:
            seq = F.pad(cache.ids[:, 0 : ids.size(1) + 2], (1, 0), value=v11_core.MISSING)
        else:
            seq = cache.ids[:, t - 1 : t + ids.size(1) + 2]
    prev = seq[:, 2:-1].masked_fill(ids == v11_core.BOS, v11_core.MISSING)
    prev2 = seq[:, 1:-2].masked_fill((prev == v11_core.BOS) | (prev == v11_core.MISSING), v11_core.MISSING)
    prev3 = seq[:, :-3].masked_fill((prev2 == v11_core.BOS) | (prev2 == v11_core.MISSING), v11_core.MISSING)
    return prev3, prev2, prev


class SkipHashStaticV26(v25_arms.SkipHashStatic):
    """Unified N2 SkipHashEngram supporting P1 (KappaGapEngram) and Q3 (ContextKeyedEngram)."""

    def __init__(self, c, *, kappa: torch.Tensor | None = None, use_p1: bool = False, use_q3: bool = False):
        super().__init__(c)
        self.use_p1 = use_p1
        self.use_q3 = use_q3
        if use_p1:
            if kappa is None:
                raise ValueError("P1 requires kappa table")
            self.register_buffer("kappa", kappa.to(torch.int32), persistent=True)
        if use_q3:
            del self.gates
            self.ctx_key = nn.ModuleList(v11_core.Linear(c.d, 2 * c.mem, bias=False) for _ in c.static_layers)
            self.mod_gain = nn.ParameterList(nn.Parameter(torch.zeros(8, 16)) for _ in c.static_layers)
            self.slice_log_tau = nn.ParameterList(
                nn.Parameter(torch.full((8,), math.log(4.0))) for _ in c.static_layers
            )
            self.slice_bias = nn.ParameterList(nn.Parameter(torch.full((8,), 0.5)) for _ in c.static_layers)

    def forward(self, a, b, z, draw=None, *, c3=None):
        bi_in = torch.stack((b, z), -1)
        skip2_in = torch.stack((a, z), -1)
        tri_in = torch.stack((a, b, z), -1)
        if self.use_p1:
            if c3 is None:
                raise ValueError("P1 requires prev3 (c3) history ids")
            k = self.kappa.long()
            kb, kz, ka = k[b], k[z], k[a]
            k_bi = torch.stack((kb, kz), -1)
            k_tri = torch.stack((ka, kb, kz), -1)
            skip3_in = torch.stack((c3, z), -1)
            keys0 = (bi_in, bi_in, k_bi, skip2_in)
            keys1 = (tri_in, tri_in, k_tri, skip3_in)
            idx0 = torch.stack(
                [
                    v25_arms.hash_ngram_seeded(keys0[slot], self.c.bi, s, m, mx) + slot * self.c.bi
                    for s, m, mx, slot in v25_arms._HASH_SPEC_0
                ],
                dim=-1,
            )
            idx1 = torch.stack(
                [
                    v25_arms.hash_ngram_seeded(keys1[slot], self.c.tri, s, m, mx) + slot * self.c.tri
                    for s, m, mx, slot in v25_arms._HASH_SPEC_1
                ],
                dim=-1,
            )
        else:
            idx0 = torch.stack(
                [
                    v25_arms.hash_ngram_seeded(skip2_in if slot == 3 else bi_in, self.c.bi, s, m, mx)
                    + slot * self.c.bi
                    for s, m, mx, slot in v25_arms._HASH_SPEC_0
                ],
                dim=-1,
            )
            idx1 = torch.stack(
                [
                    v25_arms.hash_ngram_seeded(skip2_in if slot == 3 else tri_in, self.c.tri, s, m, mx)
                    + slot * self.c.tri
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
            mem = mem * (draw >= self.drop_buf)
        return mem

    def inject(self, h, mem, index):
        if not self.use_q3:
            return super().inject(h, mem, index)
        h_hat = F.rms_norm(h.float(), (self.c.d,), eps=1e-5).to(h.dtype)
        k = self.ctx_key[index](h_hat).float().unflatten(-1, (8, 16))
        m = mem.float().unflatten(-1, (8, 16))
        cos_sim = (F.normalize(k, dim=-1, eps=1e-8) * F.normalize(m, dim=-1, eps=1e-8)).sum(-1)
        tau = self.slice_log_tau[index].clamp(math.log(0.5), math.log(16.0)).exp()
        alpha = v11_core.gate_sigmoid(self, tau * cos_sim + self.slice_bias[index]).unsqueeze(-1)
        m_mod = alpha * (m * (1.0 + torch.tanh(self.mod_gain[index]) * torch.tanh(k)))
        return h + self.out[index](m_mod.flatten(-2).to(h.dtype))


class DualCopyDocV26(v25_arms.DualCopyDoc):
    """Unified N4 DualCopyDoc supporting P2 (CopyBridge), Q2 (CopyCtxReadout), and P4 (CanonMatch)."""

    def __init__(
        self,
        c,
        *,
        use_p2: bool = False,
        use_q2: bool = False,
        use_p4: bool = False,
        kappa: torch.Tensor | None = None,
    ):
        super().__init__(c)
        if use_p2 and use_q2:
            raise ValueError("use_p2 and use_q2 are mutually exclusive")
        self.use_p2 = use_p2
        self.use_q2 = use_q2
        self.use_p4 = use_p4
        if use_p2:
            self.bridge = v11_core.Linear(64, c.d, bias=False)
            nn.init.zeros_(self.bridge.weight)
        if use_q2:
            self.copy_out = v11_core.Linear(64, c.d, bias=False)
            nn.init.normal_(self.copy_out.weight, std=0.02 / math.sqrt(2 * c.layers))
            self.copy_out_ctrl = nn.Parameter(torch.zeros(2, 3))
        if use_p4:
            if kappa is None:
                raise ValueError("P4 requires kappa table")
            self.register_buffer("kappa", kappa.to(torch.int32), persistent=True)
            self.beta3 = nn.Parameter(torch.zeros(2))
            self.beta4 = nn.Parameter(torch.zeros(2))

    def forward(self, h, x, prev2, prev, allowed, cache, draw=None):
        z = h
        q = self._rms_head(self.q(z).float().unflatten(-1, (2, 32)), self.qn_w)
        key = self._rms_head(self.k(z).float().unflatten(-1, (2, 32)), self.kn_w)
        v = self.v(z)
        key_flat = key.flatten(-2)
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
        valid_p1 = (p1 != v11_core.BOS) & (p1 != v11_core.MISSING)
        same = (x[:, :, None] == p1[:, None, :]) & valid_p1[:, None, :]
        two = same & (prev[:, :, None] == p2[:, None, :]) & (p2 != v11_core.MISSING)[:, None, :]
        if self.use_p4:
            k_tbl = self.kappa.long()
            kx, kp1 = k_tbl[x], k_tbl[p1]
            same_k = (kx[:, :, None] == kp1[:, None, :]) & valid_p1[:, None, :] & ~same
            two_k = (
                (same | same_k)
                & (k_tbl[prev][:, :, None] == k_tbl[p2][:, None, :])
                & (p2 != v11_core.MISSING)[:, None, :]
                & ~two
            )
        else:
            same_k = two_k = None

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
            if self.use_p4:
                sc = sc + self.beta3[m] * same_k + self.beta4[m] * two_k
            c_proxy = None if cache is None else v25_arms._HeadAlignCache(cache, m)
            sc, extra_m, lift_m = self.witness[m](sc, legal, confirmed, c_proxy)
            att_m = v11_core.masked_attention(sc, legal)
            ctx_m = v11_core.tile_bmm(self, att_m, v_h[:, :, m].float()).float()
            peak_m = sc.masked_fill(~legal, torch.finfo(sc.dtype).min).amax(-1).masked_fill(~present, 0.0)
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

        h_delta = None
        if self.use_p2:
            ctx_masked = ctx * present.to(torch.float32).unsqueeze(-1)
            h_delta = self.bridge(ctx_masked.to(h.dtype))
        elif self.use_q2:
            c_parts = []
            for m in (0, 1):
                w_m = self.copy_out_ctrl[m].float()
                s_m = 0.5 * torch.tanh(w_m[0] + w_m[1] * (peaks[m] / 8.0) + w_m[2] * sharps[m])
                c_parts.append(F.rms_norm(ctxs[m].float(), (32,), eps=1e-5) * s_m.unsqueeze(-1))
            ctx_gated = torch.cat(c_parts, dim=-1) * present.to(torch.float32).unsqueeze(-1)
            h_delta = self.copy_out(ctx_gated.to(h.dtype))

        detail = dict(
            lift=(pi0 * lifts[0] + pi1 * lifts[1]).detach(),
            pi0=pi0.detach(),
            guard_weight=self.confidence,
            pre_gate=gate,
        )
        if h_delta is not None:
            detail["h_delta"] = h_delta
        lam = torch.where(present, v11_core.gate_sigmoid(self, gate), 0.0)
        return dict(alpha=alpha, src=src, lam=lam, gate_logit=gate, enabled=present, **detail)


class OctaSemBank(nn.Module):
    """Q1: 8-head (8x64x16x32) SharedSemBank with exact zero bank param/FLOP/bandwidth delta."""

    def __init__(self, c):
        super().__init__()
        h, n, dk, dv = 2 * c.sem_heads, c.sem_side, c.sem_key // 2, c.sem_value // 2
        self.k1 = nn.Parameter(torch.randn(h, n, dk) / math.sqrt(dk))
        self.k2 = nn.Parameter(torch.randn(h, n, dk) / math.sqrt(dk))
        self.values = nn.Embedding(h * n * n, dv)
        nn.init.normal_(self.values.weight, std=0.02)
        self.u = nn.Parameter(torch.randn(h, n, 8) / math.sqrt(8.0))


class OctaSemReader(nn.Module):
    """Q1: Octa-head subspace reader + Voronoi-tangent modulation + 8 match/sharpness gates."""

    decode_tie = 2.0**-15

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.h = 2 * c.sem_heads
        self.n = c.sem_side
        self.dk = c.sem_key // 2
        self.dv = c.sem_value // 2
        self.top = min(self.n * self.n, 4)
        self.shortlist = min(self.n * self.n, 8)
        self.pre = v11_core.norm(c.d)
        self.query = v11_core.Linear(c.d, 2 * self.h * self.dk, bias=False)
        self.log_tau = nn.Parameter(torch.full((self.h,), math.log(8.0)))
        for name in ("b1", "b2", "ema1", "ema2"):
            self.register_buffer(name, torch.zeros(self.h, self.n))
        self.register_buffer("offset", torch.arange(self.h).view(1, 1, self.h, 1) * self.n * self.n, persistent=False)
        self.read_w = nn.Parameter(torch.ones(self.h, self.dv))
        self.out = v11_core.Linear(self.h * self.dv, c.d, bias=False)
        nn.init.normal_(self.out.weight, std=0.02 / math.sqrt(2 * c.layers))
        self.gate_ctx = v11_core.Linear(c.d, self.h, bias=True)
        nn.init.normal_(self.gate_ctx.weight, std=0.01)
        nn.init.constant_(self.gate_ctx.bias, -0.3)
        self.gate_val = nn.Parameter(torch.zeros(self.h, self.dv))
        self.tan_scale = nn.Parameter(torch.zeros(self.h, 2 * self.dk))
        self.eta = nn.Parameter(torch.zeros(self.h))
        self.w_match = nn.Parameter(torch.zeros(self.h))
        self.w_sharp = nn.Parameter(torch.zeros(self.h))
        self.bias_rate = 0.025

    def tie_order(self, descending, slots, k):
        breaks = descending[..., :-1] - descending[..., 1:] > self.decode_tie
        group = F.pad(breaks.long(), (1, 0)).cumsum(-1)
        key = group * (self.n**2) + slots
        return key.topk(k, largest=False).indices

    def forward(self, h, info, bank, replay=None, layer=None, dynamic=None, ids=None, cache=None):
        with torch.autocast(h.device.type, enabled=False):
            z = self.pre(h.float())
            q = self.query(z).reshape(-1, self.h, 2, self.dk).transpose(0, 1)
            a, b = F.normalize(q, dim=-1, eps=1e-8).unbind(2)
            tau = self.log_tau.clamp(math.log(2.0), math.log(32.0)).exp()[:, None, None]
            k1n, k2n = F.normalize(bank.k1, dim=-1), F.normalize(bank.k2, dim=-1)
            left = v11_core.tile_bmm(self, a, k1n.mT) * tau
            right = v11_core.tile_bmm(self, b, k2n.mT) * tau
            ab = F.normalize(torch.cat((a[..., :4], b[..., :4]), -1), dim=-1)
            term = v11_core.tile_bmm(self, ab, F.normalize(bank.u, dim=-1).mT)
            term = term - term.mean(-1, keepdim=True)
            lam = (tau / 16.0) * F.softplus(self.eta.view(-1, 1, 1) + _INV_SOFTPLUS_1)
            with torch.no_grad():
                stable = not self.training and left.device.type == "cpu"
                extra = int(stable or replay is not None)
                count = min(self.n * self.n, self.shortlist + extra)
                scores, i, j = v11_semantic.marginal_top(left + self.b1[:, None], right + self.b2[:, None], count)
                m = self.shortlist
                if stable:
                    chosen = self.tie_order(scores, i * self.n + j, m)
                    i, j = i.gather(-1, chosen), j.gather(-1, chosen)
                    shortlist_scores = scores.gather(-1, chosen)
                else:
                    i, j = i[..., :m], j[..., :m]
                    shortlist_scores = scores[..., :m]
                ranked = shortlist_scores + lam * term.gather(-1, i ^ j)
                best, order = ranked.topk(min(m, self.top + extra))
                if stable:
                    choice = self.tie_order(best, (i * self.n + j).gather(-1, order), self.top)
                    order = order.gather(-1, choice)
                else:
                    order = order[..., : self.top]
                i, j = i.gather(-1, order), j.gather(-1, order)
                if replay is not None:
                    close = torch.zeros_like(scores[..., :1], dtype=torch.bool)
                    if count > m:
                        close = scores[..., m - 1 : m] - scores[..., m : m + 1] <= self.decode_tie
                    if self.top < m:
                        close = close | (best[..., self.top - 1 : self.top] - best[..., self.top : self.top + 1] <= self.decode_tie)
                    ids_r = replay.resolve(layer, i * self.n + j, close)
                    i, j = ids_r // self.n, ids_r % self.n
            raw = left.gather(-1, i) + right.gather(-1, j) + lam * term.gather(-1, i ^ j)
            prob = raw.softmax(-1)
            match_q = raw.amax(-1) / tau.squeeze(-1)
            sharp_q = prob.amax(-1).clamp_min(1e-6).log()
            k1_sel = k1n.unsqueeze(1).expand(-1, a.size(1), -1, -1).gather(2, i.unsqueeze(-1).expand(-1, -1, -1, self.dk))
            k2_sel = k2n.unsqueeze(1).expand(-1, b.size(1), -1, -1).gather(2, j.unsqueeze(-1).expand(-1, -1, -1, self.dk))
            delta = torch.cat((a - (prob.unsqueeze(-1) * k1_sel).sum(-2), b - (prob.unsqueeze(-1) * k2_sel).sum(-2)), -1)
            idx = (i * self.n + j).transpose(0, 1).reshape(*h.shape[:2], self.h, self.top)
            prob_bt = prob.transpose(0, 1).reshape(*h.shape[:2], self.h, self.top)
            delta_bt = delta.transpose(0, 1).reshape(*h.shape[:2], self.h, 2 * self.dk)
            m_bt = match_q.transpose(0, 1).reshape(*h.shape[:2], self.h)
            s_bt = sharp_q.transpose(0, 1).reshape(*h.shape[:2], self.h)
        v = bank.values(idx + self.offset)
        r_norm = F.rms_norm((v * prob_bt[..., None]).sum(-2).float(), (self.dv,), eps=1e-5) * self.read_w.float()
        tan_mod = 1.0 + 0.5 * torch.tanh(self.tan_scale.float()) * torch.tanh(4.0 * delta_bt.float())
        r_mod = (r_norm.unflatten(-1, (self.dv // (2 * self.dk), 2 * self.dk)) * tan_mod.unsqueeze(-2)).flatten(-2)
        g_logit = (
            self.gate_ctx(z).float()
            + (r_norm * self.gate_val.float()).sum(-1)
            + self.w_match.float() * m_bt
            + self.w_sharp.float() * s_bt
        )
        gate = v11_core.gate_sigmoid(self, g_logit).unsqueeze(-1)
        weights = prob_bt.detach()
        if self.training:
            idx, perm = idx.sort(dim=-1)
            weights = weights.gather(-1, perm)
        info.update(slots=idx, probs=weights, gate=gate.detach().mean((-1, -2)))
        return h + self.out((r_mod * gate).flatten(-2).to(h.dtype))

    @torch.no_grad()
    def usage(self, slots, valid):
        ids = slots.permute(2, 0, 1, 3).reshape(self.h, -1)
        weight = valid.flatten().float().repeat_interleave(self.top)[None].expand_as(ids)
        denom = weight[0].sum()
        counts = tuple(
            torch.zeros_like(self.b1).scatter_add_(1, side, weight) for side in (ids // self.n, ids % self.n)
        )
        return counts, denom

    @torch.no_grad()
    def commit(self, counts, denom):
        if not self.training:
            return
        rate = float(getattr(self, "bias_rate", 0.025))
        if rate <= 0.0:
            return
        for count, bias, ema in zip(counts, (self.b1, self.b2), (self.ema1, self.ema2), strict=True):
            relative = count * (self.n / denom.clamp_min(1.0)) - 1.0
            present = denom > 0
            ema.lerp_(relative.clamp(-1.0, 4.0), 0.15 * present.float())
            updated = bias - rate * (2.0 * ema).tanh()
            bias.copy_(torch.where(present, (updated - updated.mean(-1, keepdim=True)).clamp(-6.0, 6.0), bias))

    @torch.no_grad()
    def after_step(self, slots, valid):
        if self.training:
            self.commit(*self.usage(slots, valid))


class GramSchmidtDepthRoute(v11_core.DepthRoute):
    """Q4: Signed Gram-Schmidt DepthRoute with cosine-aware pull & fused single-bmm backout."""

    def __init__(self, c, k_vis: int):
        super().__init__(c)
        with torch.no_grad():
            self.identity_logit.fill_(2.2)
            self.value_logits.fill_(-1.5)
        self.cos_gamma = nn.Parameter(torch.tensor(0.0))
        self.back_lam = nn.Parameter(torch.zeros(k_vis))
        self.back_gs = nn.Parameter(torch.zeros(k_vis))

    def forward(self, x, bank):
        with torch.autocast(x.device.type, enabled=False):
            b, t, k, d = bank.shape
            xf = x.float()
            scale = (xf.square().mean(-1, keepdim=True) + 1e-5).sqrt()
            x_hat = xf / scale
            c_align = (x_hat.unsqueeze(-2) * bank).mean(-1)
            if v11_core.stable_cpu(self, bank):
                score = v11_core.linear(bank.double(), self.query.double()[None]).float().squeeze(-1) + self.cos_gamma * c_align
            else:
                score = v11_core.linear(bank, self.query[None]).squeeze(-1) + self.cos_gamma * c_align
            null = (self.identity_logit + math.log(k)).expand(b, t, 1)
            weights = torch.cat((null, score), -1).softmax(-1)
            net_w = weights[..., 1:] - (self.back_lam + torch.tanh(self.back_gs) * c_align)
            read = v11_core.tile_bmm(self, net_w.reshape(b * t, 1, k), bank.reshape(b * t, k, d)).view(b, t, d)
            routed = (xf * weights[..., :1] + scale * read).to(x.dtype)
        return routed, weights.detach()


def _v26_block_forward_q5(self, x, rope, allowed, cache, idx, value0, route, rel, *, trial=False):
    h_q, c1 = self.hc[0](x)
    p_q = self.pre(h_q)
    z_q = self.canon[0](p_q, rel, cache, idx, 0)
    a, value0 = v25_arms._v25_block_attention(self, z_q, rope, allowed, cache, idx, value0, route, rel)
    u = F.rms_norm(self.chan_gate(z_q).float(), (32,), eps=1e-5)
    d_rope = u.unsqueeze(-2) * self.chan_pol[:, 0, :].float()
    d_nope = u.unsqueeze(-2) * self.chan_pol[:, 1, :].float()
    delta_g = torch.cat((d_rope[..., :16], d_nope[..., :16], d_rope[..., 16:], d_nope[..., 16:]), -1)
    gate = v11_core.gate_sigmoid(self, self.output_gate(z_q).float().unsqueeze(-1) + delta_g)
    a = a * gate.to(a.dtype)
    x = self.hc[0].write(x, c1, self.out(a.flatten(2)))

    h_1, c2 = self.hc[1](x)
    p_1 = self.post(h_1)
    z_1 = self.canon[1](p_1, rel, cache, idx, 1)
    if self.experts is not None:
        delta, info = self.experts(z_1, self.mlp(z_1), trial=trial)
    else:
        delta, info = self.mlp(z_1), None
    return self.hc[1].write(x, c2, delta), value0, info


def _v26_model_features(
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

    v26 = getattr(self, "v26_flags", frozenset())
    if "p1" in v26:
        c3, a, b = history_ids_3(ids, cache)
    else:
        a, b = v11_core.history_ids(ids, cache)
        c3 = None

    rel, allowed = (
        prepared
        if prepared is not None
        else v11_core.masks(ids, cache, isolated, pack=self.pack_documents if cache is None else None)
    )
    local = v11_core.sliding_mask(allowed, ids, cache, self.window) if self.local_layers else None
    rope = tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())
    x = self.emb(ids)
    if "p1" in v26:
        mem = self.memory(a, b, ids, None if draws is None else draws[0], c3=c3)
    else:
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
        block_mask = local if i in self.local_layers else allowed
        streams, value0, details = block(streams, rope, block_mask, cache, i, value0, route, rel, trial=trial)
        if details is not None:
            info["moe"][str(i)] = details
    info["address_replays"] = int(replay is not None and replay.addresses is not None)
    if cache is not None:
        cache.save_streams(streams)

    x0, x1 = streams.unbind(-2)
    if "q4" in v26:
        cos_01 = (
            F.rms_norm(x0.float(), (self.c.d,), eps=1e-5) * F.rms_norm(x1.float(), (self.c.d,), eps=1e-5)
        ).mean(-1, keepdim=True)
        beta = (self.backout_beta.float() + 0.25 * torch.tanh(self.backout_beta_cos.float()) * cos_01).clamp(0.0, 1.0)
        h_fin = beta * x0.float() + (1.0 - beta) * x1.float()
        rho = h_fin.square().mean(-1, keepdim=True).add(1e-5).sqrt()
        c_taps = checkpoints[..., 1:4, :].float()
        c_align = ((h_fin / rho).unsqueeze(-2) * c_taps).mean(-1)
        eff_lam = self.backout_lam.float() + torch.tanh(self.backout_gs.float()) * c_align
        h_lm = self.final((h_fin - rho * (eff_lam.unsqueeze(-1) * c_taps).sum(-2)).to(x0.dtype))
    else:
        beta = self.backout_beta.to(x0.dtype)
        h_fin = beta * x0 + (1.0 - beta) * x1
        rho = h_fin.float().square().mean(-1, keepdim=True).add(1e-5).sqrt()
        c_taps = checkpoints[..., 1:4, :].float()
        h_fin = (h_fin.float() - rho * (self.backout_lam.view(1, 1, 3, 1) * c_taps).sum(-2)).to(h_fin.dtype)
        h_lm = self.final(h_fin)

    if "p5" in v26:
        bp = self.ptr_backout_beta.to(x0.dtype)
        u_ptr = bp * x0 + (1.0 - bp) * x1
        rho_p = u_ptr.float().square().mean(-1, keepdim=True).add(1e-5).sqrt()
        c_all = checkpoints[..., 0:4, :].float()
        u_ptr = (u_ptr.float() - rho_p * (self.ptr_backout_mu.view(1, 1, 4, 1) * c_all).sum(-2)).to(u_ptr.dtype)
        h_ptr = self.final(u_ptr)
    else:
        h_ptr = h_lm

    info["pointer"] = self.pointer(h_ptr, ids, a, b, allowed, cache, None if draws is None else draws[1])
    if "h_delta" in info["pointer"]:
        h_lm = h_lm + info["pointer"]["h_delta"]
    if cache is not None:
        cache.pos += ids.size(1)
    return h_lm, info


def _v26_head_tile(hidden, weight, labels, confidence, z_loss_val):
    logits = F.linear(hidden, weight).float()
    lp = logits.log_softmax(-1)
    nll = F.nll_loss(lp, labels, ignore_index=-100, reduction="none")
    peak = lp.detach().amax(-1) if confidence else None
    z = (logits.logsumexp(-1).square() * z_loss_val).masked_fill(labels < 0, 0.0)
    return nll, peak, z


def _v26_likelihood(hidden, weight, y, pointer, chunk, z_loss_buf, training: bool):
    from torch.utils.checkpoint import checkpoint

    h, flat_y = hidden.flatten(0, -2), y.reshape(-1)
    guard = pointer is not None and "guard_weight" in pointer
    z_val = z_loss_buf if training else 0.0
    losses, peaks, penalties = [], [], []
    for start in range(0, flat_y.numel(), chunk):
        args = (h[start : start + chunk], weight, flat_y[start : start + chunk], guard, z_val)
        if torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad):
            ce, peak, pen = checkpoint(_v26_head_tile, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            ce, peak, pen = _v26_head_tile(*args)
        losses.append(ce)
        penalties.append(pen)
        if guard:
            peaks.append(peak)
    base = torch.cat(losses).view_as(y)
    penalty = torch.cat(penalties).view_as(y)
    if guard:
        v11_core.apply_confidence(pointer, torch.cat(peaks).view_as(y))
    mass = v11_core.target_mass(pointer, y)
    pointer["target_mass"] = mass.detach()
    mixed = v11_core.mix_nll(base, mass, pointer["gate_logit"], pointer["enabled"]).masked_fill(y < 0, 0.0)
    return mixed, base, penalty


def _v26_model_objective(self, x, y, isolated=None, prepared=None, *, trial=False, draws=None):
    if prepared is None:
        prepared = v11_core.masks(x, None, isolated, self.pack_documents if self.training else None)
    h, info = self.features(x, isolated=isolated, prepared=prepared, trial=trial, draws=draws)
    weight = self.emb.weight[: v11_core.V]
    y = y.masked_fill(y == v11_core.BOS, -100)
    v26 = getattr(self, "v26_flags", frozenset())
    if "j2" in v26:
        mix, base, penalty = _v26_likelihood(
            h, weight, y, info["pointer"], self.c.chunk_tokens, self.z_loss_buf, self.training
        )
    else:
        z = self.c.z_loss if self.training else 0.0
        mix, base, penalty = v11_core.likelihood(h, weight, y, info["pointer"], self.c.chunk_tokens, z_loss=z)
    valid = y >= 0
    n = valid.sum().clamp_min(1)
    main = (mix + penalty).sum() / n
    raw_anchor = base.sum() / n
    info["draft_losses"] = main.new_empty(0)
    info["loss_parts"] = torch.stack((main, raw_anchor)).detach()
    if "j5" in v26:
        lam_sg = info["pointer"]["lam"].detach()
        anchor_eff = (base * ((1.0 - 0.75 * lam_sg) * valid)).sum() / n
        tok_scale = (n.float() / float(x.numel())).clamp_max(1.0)
        return tok_scale * (main + self.anchor_buf * anchor_eff), info
    return main + self.anchor_buf * raw_anchor, info


def _patch_bias_rate_commit(model):
    """Enable J2 LR-coupled bias_rate on both V25RoutedExperts and v11_semantic.Semantic."""
    for i in model.sites:
        exp = model.layers[i].experts
        exp.bias_rate = 0.025

        @torch.no_grad()
        def _exp_commit(self_e, counts):
            if not self_e.training:
                return
            rate = float(getattr(self_e, "bias_rate", 0.025))
            if rate <= 0.0:
                return
            c = counts.float()
            denom = c.sum()
            r = (len(self_e.bias) * c / denom.clamp_min(1.0) - 1.0).clamp(-1.0, 4.0)
            ema = 0.85 * self_e.ema + 0.15 * r
            update = self_e.bias - rate * torch.tanh(2.0 * ema)
            b = (update - update.mean()).clamp(-6.0, 6.0)
            self_e.ema.copy_(torch.where(denom > 0, ema, self_e.ema))
            self_e.bias.copy_(torch.where(denom > 0, b, self_e.bias))

        exp.commit = types.MethodType(_exp_commit, exp)

    for r in model.semantic.values():
        if isinstance(r, OctaSemReader):
            continue
        r.bias_rate = 0.025

        @torch.no_grad()
        def _sem_commit(self_s, counts, denom):
            if not self_s.training:
                return
            rate = float(getattr(self_s, "bias_rate", 0.025))
            if rate <= 0.0:
                return
            for count, bias, ema in zip(counts, (self_s.b1, self_s.b2), (self_s.ema1, self_s.ema2), strict=True):
                relative = count * (self_s.c.sem_side / denom.clamp_min(1.0)) - 1.0
                present = denom > 0
                ema.lerp_(relative.clamp(-1.0, 4.0), 0.15 * present.float())
                updated = bias - rate * (2.0 * ema).tanh()
                bias.copy_(
                    torch.where(present, (updated - updated.mean(-1, keepdim=True)).clamp(-6.0, 6.0), bias)
                )

        r.commit = types.MethodType(_sem_commit, r)


def _apply_exact_folded_norm(block, fold_count: int):
    if fold_count <= 0:
        return
    if isinstance(block.post, v11_frontier.FoldedNorm):
        d = block.c.d
        old_free = block.post.weight.detach().clone()
        full_w = torch.ones(d, device=old_free.device, dtype=old_free.dtype)
        full_w[: len(old_free)] = old_free
    else:
        full_w = block.post.weight.detach().clone()
    folded = v11_frontier.FoldedNorm(block.c.d, fold_count)
    with torch.no_grad():
        folded.weight.copy_(full_w[: block.c.d - fold_count])
    block.post = folded


def _reinit_ffn(block, new_width: int, seed: int):
    d = block.c.d
    if block.experts is not None:
        routed_active = getattr(block.experts, "top_k", 2) * block.experts.up.size(1)
        scale = math.sqrt(2304.0 / (new_width + routed_active))
    else:
        scale = 1.0
    std = 0.02 / math.sqrt(2 * block.c.layers) * scale
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        block.up = v11_core.Linear(d, new_width, bias=False)
        block.down = v11_core.Linear(new_width, d, bias=False)
        nn.init.normal_(block.down.weight, std=std)
    block.c = replace(block.c, ff=new_width)


def build_v26_model(
    arm_token: str,
    seed: int = SEED,
    *,
    tokenizer_path: str | Path | None = None,
    synthetic_kappa: bool = False,
) -> v11_models.Model:
    """Build any Kora v2.6 arm cleanly on top of the verified Kora v2.5 champion."""
    canon, v26 = resolve_v26_arm(arm_token)
    m = v25_arms.build_v25_model("CUSTOM:" + "+".join(V25_BASE_FLAGS), seed=seed)
    m.arena_name = canon
    m.v26_flags = v26

    # Always attach z_loss_buf (zero cost; used by J2)
    m.register_buffer("z_loss_buf", torch.tensor(m.c.z_loss, dtype=torch.float32), persistent=False)

    # P3: EngramRelay (static_layers (1, 10) -> (1, 5), zero params/FLOPs)
    if "p3" in v26:
        m.c = replace(m.c, static_layers=(1, 5))
        m.memory.c = m.c

    # Optional deterministic kappa table (shared by P1 and P4)
    kappa = None
    kappa_meta = None
    if v26 & {"p1", "p4"}:
        kappa, n_cls, k_sha = build_kappa_table(tokenizer_path=tokenizer_path, synthetic=synthetic_kappa)
        kappa_meta = dict(classes=n_cls, sha256=k_sha)
        if synthetic_kappa:
            kappa_meta["synthetic"] = True
    m.kappa_meta = kappa_meta

    # 1. Exact additive FFN trim schedule (disjoint from v2.5's L9 -2)
    trim_by_layer: dict[int, int] = {}
    if "p2" in v26:
        trim_by_layer[7] = trim_by_layer.get(7, 0) + 32
    if "q1" in v26:
        trim_by_layer[8] = trim_by_layer.get(8, 0) + 11
    if "q2" in v26:
        for i in range(2, 10):
            trim_by_layer[i] = trim_by_layer.get(i, 0) + 4
    if "q3" in v26:
        for i in range(2, 9):
            trim_by_layer[i] = trim_by_layer.get(i, 0) + 16
        trim_by_layer[9] = trim_by_layer.get(9, 0) + 15
    if "q5" in v26:
        for i in (0, 1, 8, 9, 10, 11):
            trim_by_layer[i] = trim_by_layer.get(i, 0) + 16
        for i in range(2, 8):
            trim_by_layer[i] = trim_by_layer.get(i, 0) + 17

    for layer_i, trim in sorted(trim_by_layer.items()):
        blk = m.layers[layer_i]
        new_ff = blk.c.ff - trim
        if new_ff <= 0:
            raise ValueError(f"FFN width underflow at layer {layer_i}: {new_ff}")
        _reinit_ffn(blk, new_ff, (seed + 96100 + layer_i) % 2**63)

    # 2. P1 / Q3: SkipHashStaticV26 (preserving exact N2 initial weights where unchanged!)
    if v26 & {"p1", "q3"}:
        old_mem = m.memory
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((seed + 96200) % 2**63)
            new_mem = SkipHashStaticV26(
                m.c, kappa=kappa, use_p1=("p1" in v26), use_q3=("q3" in v26)
            )
        with torch.no_grad():
            for nt, ot in zip(new_mem.tables, old_mem.tables, strict=True):
                nt.weight.copy_(ot.weight)
            for no, oo in zip(new_mem.out, old_mem.out, strict=True):
                no.weight.copy_(oo.weight)
            if not ("q3" in v26):
                for ng, og in zip(new_mem.gates, old_mem.gates, strict=True):
                    ng.weight.copy_(og.weight)
                    ng.bias.copy_(og.bias)
        m.memory = new_mem

    # 3. P2 / Q2 / P4: DualCopyDocV26 (preserving exact N4 initial weights for bit-exact step-0!)
    if v26 & {"p2", "q2", "p4"}:
        old_ptr = m.pointer
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((seed + 96300) % 2**63)
            new_ptr = DualCopyDocV26(
                m.c,
                use_p2=("p2" in v26),
                use_q2=("q2" in v26),
                use_p4=("p4" in v26),
                kappa=kappa,
            )
        with torch.no_grad():
            for attr in ("q", "k", "v", "gate", "head_ctrl"):
                getattr(new_ptr, attr).load_state_dict(getattr(old_ptr, attr).state_dict())
            for attr in ("qn_w", "kn_w", "log_scale", "beta1", "beta2", "confidence", "w_sharp", "u_cmp", "self_bias_1"):
                getattr(new_ptr, attr).copy_(getattr(old_ptr, attr))
            new_ptr.witness.load_state_dict(old_ptr.witness.state_dict())
        m.pointer = new_ptr

    # 4. Q1: OctaSemBank + OctaSemReader
    if "q1" in v26:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((seed + 96400) % 2**63)
            m.bank = OctaSemBank(m.c)
            new_sem = nn.ModuleDict()
            for r in m.c.readers:
                new_sem[str(r)] = OctaSemReader(m.c)
            m.semantic = new_sem
        m.sem_heads_eff = 2 * m.c.sem_heads
    else:
        m.sem_heads_eff = m.c.sem_heads

    # 5. Q4: GramSchmidtDepthRoute + G3+ readout scalars (step-0 neutral!)
    if "q4" in v26:
        new_depth = nn.ModuleDict()
        for i in range(1, m.c.layers):
            key = str(i)
            old_r = m.depth[key]
            k_vis = i // m.c.depth_stride + 1
            gs_r = GramSchmidtDepthRoute(m.c, k_vis)
            with torch.no_grad():
                gs_r.query.copy_(old_r.query)
                gs_r.identity_logit.copy_(old_r.identity_logit)
                gs_r.value_logits.copy_(old_r.value_logits)
            new_depth[key] = gs_r
        m.depth = new_depth
        m.backout_gs = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        m.backout_beta_cos = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    # 6. P5: PtrBackout (+5 scalars, step-0 neutral vs G3!)
    if "p5" in v26:
        m.ptr_backout_beta = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))
        m.ptr_backout_mu = nn.Parameter(torch.zeros(4, dtype=torch.float32))

    # 7. Q5: KroneckerAttnGate (zero-init chan_pol -> step-0 bit-identical!)
    if "q5" in v26:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((seed + 96500) % 2**63)
            for blk in m.layers:
                blk.chan_gate = v11_core.Linear(m.c.d, 32, bias=False)
                blk.chan_pol = nn.Parameter(torch.zeros(m.c.heads, 2, 32))
                blk.forward = types.MethodType(_v26_block_forward_q5, blk)

    # 8. Exact FoldedNorm scalar compensation across dense layers (L0, L1, L10, L11)
    fold_totals = {
        0: 361 if "q1" in v26 else 0,
        1: 30 if "q3" in v26 else 0,
        10: 19 + (6 if "q2" in v26 else 0),  # 19 from v2.5 (g3+n4)
        11: (4 if "p4" in v26 else 0) + (5 if "p5" in v26 else 0) + (73 if "q4" in v26 else 0),
    }
    for layer_i, count in fold_totals.items():
        if count > 0:
            _apply_exact_folded_norm(m.layers[layer_i], count)

    # 9. Bind v2.6 features, objective, and J2 bias_rate hooks
    m.features = types.MethodType(_v26_model_features, m)
    m.objective = types.MethodType(_v26_model_objective, m)
    _patch_bias_rate_commit(m)

    m.cache_dtype = m.cache_dtype
    m.configure_dispatch("tiled")
    return m


def v26_diagnostics(model: v11_models.Model) -> dict:
    diag = v25_arms.v25_diagnostics(model)
    v26 = getattr(model, "v26_flags", frozenset())
    diag["v26_flags"] = sorted(v26)
    if getattr(model, "kappa_meta", None) is not None:
        diag["kappa_meta"] = model.kappa_meta
    if "p2" in v26:
        w = model.pointer.bridge.weight.detach().float()
        diag["p2_bridge_norm"] = round(float(w.norm().item()), 5)
    if "q2" in v26:
        w = model.pointer.copy_out.weight.detach().float()
        diag["q2_copy_out_norm"] = round(float(w.norm().item()), 5)
        diag["q2_copy_out_ctrl"] = [
            [round(float(v), 4) for v in row] for row in model.pointer.copy_out_ctrl.detach().cpu().tolist()
        ]
    # SVD participation ratio of pointer.v.weight (detects rank-1 collapse vs unlock!)
    with torch.no_grad():
        s_v = torch.linalg.svdvals(model.pointer.v.weight.detach().float())
        s2 = s_v.square()
        pr_v = float((s2.sum().square() / s2.square().sum().clamp_min(1e-12)).item())
        diag["pointer_v_pr"] = round(pr_v, 3)
    if "p4" in v26:
        diag["p4_beta3"] = [round(float(v), 4) for v in model.pointer.beta3.detach().cpu().tolist()]
        diag["p4_beta4"] = [round(float(v), 4) for v in model.pointer.beta4.detach().cpu().tolist()]
    if "p5" in v26:
        diag["p5_ptr_backout_beta"] = round(float(model.ptr_backout_beta.detach().cpu().item()), 5)
        diag["p5_ptr_backout_mu"] = [round(float(v), 5) for v in model.ptr_backout_mu.detach().cpu().tolist()]
    if "q1" in v26:
        diag["q1_tan_abs_mean"] = round(
            float(
                sum(r.tan_scale.detach().float().abs().mean().item() for r in model.semantic.values())
                / len(model.semantic)
            ),
            5,
        )
        diag["q1_eta"] = {
            k: [round(float(v), 4) for v in r.eta.detach().cpu().tolist()] for k, r in model.semantic.items()
        }
    if "q3" in v26:
        diag["q3_mod_gain_abs_mean"] = round(
            float(sum(p.detach().float().abs().mean().item() for p in model.memory.mod_gain) / len(model.memory.mod_gain)),
            5,
        )
        diag["q3_slice_bias"] = [
            [round(float(v), 4) for v in p.detach().cpu().tolist()] for p in model.memory.slice_bias
        ]
    if "q4" in v26:
        diag["q4_backout_gs"] = [round(float(math.tanh(v)), 5) for v in model.backout_gs.detach().cpu().tolist()]
        diag["q4_backout_beta_cos"] = round(float(math.tanh(model.backout_beta_cos.detach().cpu().item())), 5)
        diag["q4_depth_gs_max_abs"] = round(
            float(max(r.back_gs.detach().float().tanh().abs().max().item() for r in model.depth.values())), 5
        )
    if "q5" in v26:
        sib_cos = []
        pol_abs = []
        for blk in model.layers:
            mp = blk.chan_pol.detach().float().reshape(blk.c.heads, -1)
            pol_abs.append(mp.abs().mean().item())
            for j in range(0, blk.c.heads, 2):
                a, b = mp[j], mp[j + 1]
                denom = (a.norm() * b.norm()).clamp_min(1e-12)
                sib_cos.append(float((a @ b / denom).item()))
        diag["q5_chan_pol_abs_mean"] = round(float(sum(pol_abs) / len(pol_abs)), 5)
        diag["q5_sibling_cos_mean"] = round(float(sum(sib_cos) / len(sib_cos)), 4)
    return diag
