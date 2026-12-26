"""Kora v3.0 (Wave 14) Full-Scale 103.8M / A56.6M Model & Regularizer Suite.

Implements all Hydrogen Wave 14 zero-inference-cost dynamics arms (E1-E5, E_Stack),
all Neon Wave 14 strictly iso-budget architecture arms (V1-V5, V_Stack), the full
EV_GrandStack, and a flexible CUSTOM:e1+e2+v1+... parser on top of the exact
103,823,888 stored / 56,637,968 active Kora v2.7 baseline (CUSTOM:j3+d1+d2+d3+d4).

Invariants across every arm and valid subset:
- Delta stored parameters == 0 (103,823,888)
- Delta active parameters == 0 (56,637,968)
- Delta matrix FLOPs/token <= 0 (119,826,562 baseline at T=1024)
- Delta KV cache == 0 B (12,582,912 main + 262,144 CopyDoc = 12,845,056 B BF16)
- Strict 0.0 future causal leak and 0.0 cross-BOS leak
- Exact 24/24 chunked KV-cache decode parity
"""

from __future__ import annotations

import math
import sys
import types
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _sub in reversed(("kora_v30", "kora_v28", "kora_v27", "kora_v27/rocm_pass3", "kora_v25",
                    "kora_v28_local", "kora_v27_local", "kora_v26_local", "kora_v25_dream")):
    _p = _ROOT / _sub
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

import v11_core  # noqa: E402
import v11_frontier  # noqa: E402
import v11_models  # noqa: E402
import v11_semantic  # noqa: E402
import v25_arms  # noqa: E402
import v26_arms  # noqa: E402
import v27_arms  # noqa: E402
import v28_sigreg  # noqa: E402

SEED = v27_arms.SEED
V27_BASE_TOKEN = "CUSTOM:j3+d1+d2+d3+d4"
V27_BASE_FLAGS = frozenset(("j3", "d1", "d2", "d3", "d4"))

E_FLAGS = ("e1", "e2", "e3", "e4", "e5")
V_FLAGS = ("v1", "v2", "v3", "v4", "v5")
V30_FLAGS = E_FLAGS + V_FLAGS
V30_FLAG_SET = frozenset(V30_FLAGS)

# Exact 103M deep pyramid FFN width deltas from the Wave 14 architecture spec.
# Base V27: [2304, 2304, 1152, 1152, 1152, 1152, 1152, 1152, 1104, 1054, 2256, 2256]
# V1:       [2304, 1792,  896,  896,  896,  896, 1024, 1536, 1664, 1678, 2304, 2304]
V1_WIDTH_DELTAS: dict[int, int] = {
    1: -512,
    2: -256,
    3: -256,
    4: -256,
    5: -256,
    6: -128,
    7: +384,
    8: +560,
    9: +624,
    10: +48,
    11: +48,
}
V4_ANCHOR_LAYERS: tuple[int, ...] = (0, 3, 6)

# E1 / E2 canonical constants
E1_Z_FLOOR = math.log(float(v11_core.V)) + 4.5
E1_Z_COEF = 5e-4
E2_LAM_MAX = 0.006
E2_FLOOR = 0.020
E2_BETA_HINGE = 0.005
E2_START_FRAC = 0.05
E2_RAMP_END = 0.15
E2_ANNEAL_START = 0.85
E2_SLICES = 16
E2_KNOTS = 9
E2_STRIDE = 6
E2_CHUNK = 1024

ARM_SPECS: dict[str, tuple[str, ...]] = {
    "V27_Base": (),
    # Hydrogen Wave 14 zero-inference-cost dynamics arms
    "E1_SIZ_D1": ("e1",),
    "E2_AdaSemReg": ("e2",),
    "E1_E2": ("e1", "e2"),
    "E3_HeadMuon_ZClip4": ("e3",),
    "E4_HashGuard": ("e4",),
    "E5_HeadKV_StreamBalance": ("e5",),
    "E_Stack": ("e1", "e2", "e3", "e4", "e5"),
    # Neon Wave 14 strictly iso-budget architecture arms
    "V1_DeepPyramidFFN": ("v1",),
    "V2_StreamMatchedSem": ("v2",),
    "V3_DualBandEngram": ("v3",),
    "V4_MultiAnchorValRoute": ("v4",),
    "V5_BilinearCopyVerify": ("v5",),
    "V_Stack": ("v1", "v2", "v3", "v4", "v5"),
    # Full Kora v3.0 Grand Stack
    "EV_GrandStack": ("e1", "e2", "e3", "e4", "e5", "v1", "v2", "v3", "v4", "v5"),
}

ALIASES: dict[str, str] = {
    "V27": "V27_Base",
    "E1": "E1_SIZ_D1",
    "E2": "E2_AdaSemReg",
    "E3": "E3_HeadMuon_ZClip4",
    "E4": "E4_HashGuard",
    "E5": "E5_HeadKV_StreamBalance",
    "E": "E_Stack",
    "V1": "V1_DeepPyramidFFN",
    "V2": "V2_StreamMatchedSem",
    "V3": "V3_DualBandEngram",
    "V4": "V4_MultiAnchorValRoute",
    "V5": "V5_BilinearCopyVerify",
    "V": "V_Stack",
    "EV": "EV_GrandStack",
}
ALIASES.update({name: name for name in ARM_SPECS})


def resolve_v30_arm(token: str) -> tuple[str, frozenset[str]]:
    """Resolve any named Kora v3.0 arm, short alias, or CUSTOM:e1+v2+... subset."""
    if token in ALIASES:
        canon = ALIASES[token]
        return canon, frozenset(ARM_SPECS[canon])
    if token.upper().startswith("CUSTOM:"):
        raw = token.split(":", 1)[1].strip()
        parts = [p.strip().lower() for p in raw.replace(",", "+").split("+") if p.strip()]
        if not parts:
            raise ValueError(f"Empty CUSTOM Kora v3.0 arm spec: {token!r}")
        unknown = [p for p in parts if p not in V30_FLAG_SET]
        if unknown:
            raise ValueError(f"Unknown Kora v3.0 flags in {token!r}: {unknown}")
        ordered = tuple(f for f in V30_FLAGS if f in parts)
        for name, spec in ARM_SPECS.items():
            if spec == ordered:
                return name, frozenset(ordered)
        canon = "V30_" + "_".join(f.upper() for f in ordered)
        return canon, frozenset(ordered)
    raise ValueError(f"Unknown Kora v3.0 arm token: {token!r}; valid={sorted(ARM_SPECS)}")


def e2_sem_lambda(
    step: int,
    steps: int,
    *,
    lam_max: float = E2_LAM_MAX,
    start_frac: float = E2_START_FRAC,
    ramp_end: float = E2_RAMP_END,
    anneal_start: float = E2_ANNEAL_START,
) -> float:
    """E2 AdaSemReg piecewise schedule: 5% delay, 5%->15% sin^2 ramp, flat to 85%, cosine decay."""
    if not 1 <= step <= steps:
        raise ValueError(f"Invalid step {step} for horizon {steps}")
    p = step / steps
    if p < start_frac:
        return 0.0
    if p < ramp_end:
        u = (p - start_frac) / max(1e-6, ramp_end - start_frac)
        return lam_max * (math.sin(0.5 * math.pi * u) ** 2)
    return lam_max * v28_sigreg.tail_anneal_factor(p, anneal_start)


# ---------------------------------------------------------------------------
# E1: Shift-Bounded Excess Hinge z_loss (Reference Autograd + Fast Analytic CE)
# ---------------------------------------------------------------------------

def _e1_head_tile(hidden, weight, labels, confidence: bool, z_floor: float, z_coef: float):
    logits = F.linear(hidden, weight).float()
    lp = logits.log_softmax(-1)
    nll = F.nll_loss(lp, labels, ignore_index=-100, reduction="none")
    peak = lp.detach().amax(-1) if confidence else None
    if z_coef:
        lse = logits.logsumexp(-1)
        z = ((lse - z_floor).clamp_min(0.0).square() * z_coef).masked_fill(labels < 0, 0.0)
    else:
        z = torch.zeros_like(nll)
    return nll, peak, z


def e1_likelihood(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    y: torch.Tensor,
    pointer: dict | None,
    chunk: int = 512,
    *,
    z_floor: float = E1_Z_FLOOR,
    z_coef: float = E1_Z_COEF,
):
    """Checkpointed PyTorch reference likelihood with E1 shifted excess hinge z_loss."""
    guard = pointer is not None and "guard_weight" in pointer
    h_flat, labels = hidden.flatten(0, -2), y.reshape(-1)
    losses, peaks, penalties = [], [], []
    for start in range(0, labels.numel(), chunk):
        args = (h_flat[start : start + chunk], weight, labels[start : start + chunk], guard, z_floor, z_coef)
        if torch.is_grad_enabled() and (h_flat.requires_grad or weight.requires_grad):
            ce, peak, pen = torch.utils.checkpoint.checkpoint(
                _e1_head_tile, *args, use_reentrant=False, preserve_rng_state=False
            )
        else:
            ce, peak, pen = _e1_head_tile(*args)
        losses.append(ce)
        penalties.append(pen)
        if guard:
            peaks.append(peak)
    base = torch.cat(losses).view_as(y)
    pen_t = torch.cat(penalties).view_as(y)
    if pointer is None:
        return base, base, pen_t
    if guard:
        v11_core.apply_confidence(pointer, torch.cat(peaks).view_as(y))
    mass = pointer["target_mass_tensor"] if "target_mass_tensor" in pointer else v11_core.target_mass(pointer, y)
    pointer["target_mass"] = mass.detach()
    mixed = v11_core.mix_nll(base, mass, pointer["gate_logit"], pointer["enabled"])
    return mixed.masked_fill(y < 0, 0.0), base, pen_t


class _E1LinearCopyCE(torch.autograd.Function):
    """Single-pass chunked Linear+CopyCE with E1 excess hinge z_loss (zero backward recompute)."""

    @staticmethod
    def forward(ctx, hidden, weight, y, pre, mass, enabled, guard, anchor, z_floor: float, z_coef: float, chunk: int):
        shape = y.shape
        n = y.numel()
        h_flat = hidden.reshape(n, hidden.size(-1))
        y_flat = y.reshape(n)
        pre_flat = pre.reshape(n).float()
        mass_flat = mass.reshape(n).float()
        en_flat = enabled.reshape(n).bool()
        valid_flat = y_flat >= 0
        inv_valid = valid_flat.sum().clamp_min(1).float().reciprocal()
        guard_f = guard.float()
        anchor_f = anchor.float()
        use_bf16 = hidden.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16

        with torch.autocast(hidden.device.type, enabled=False):
            x_mat = h_flat.bfloat16() if use_bf16 else h_flat.float()
            w_mat = weight.bfloat16() if use_bf16 else weight.float()
            dh = torch.empty_like(h_flat, dtype=torch.float32)
            dw = torch.zeros_like(weight, dtype=torch.float32)
            dpre = torch.zeros(n, device=hidden.device, dtype=torch.float32)
            dmass = torch.zeros(n, device=hidden.device, dtype=torch.float32)
            dguard_acc = torch.zeros((), device=hidden.device, dtype=torch.float32)
            main_acc = torch.zeros((), device=hidden.device, dtype=torch.float32)
            base_acc = torch.zeros((), device=hidden.device, dtype=torch.float32)
            peak_out = torch.empty(n, device=hidden.device, dtype=torch.float32)
            gate_out = torch.empty(n, device=hidden.device, dtype=torch.float32)
            lam_out = torch.empty(n, device=hidden.device, dtype=torch.float32)

            tile = max(1, min(chunk, n))
            for lo in range(0, n, tile):
                hi = min(n, lo + tile)
                rows = hi - lo
                xs = x_mat[lo:hi]
                ys = y_flat[lo:hi]
                vs = valid_flat[lo:hi]
                vs_f = vs.float()
                es = en_flat[lo:hi]
                ms = mass_flat[lo:hi]

                logits = (xs @ w_mat.T).float()
                lse = logits.logsumexp(-1)
                lp = logits - lse.unsqueeze(-1)
                probs = lp.exp()
                safe_y = ys.clamp_min(0)
                idx = torch.arange(rows, device=hidden.device)
                base_nll = (-lp[idx, safe_y]) * vs_f
                peak = lp.amax(-1).clamp(-12.0, 0.0)
                peak_out[lo:hi] = peak

                conf_feat = (peak + 3.0) / 3.0
                gate = pre_flat[lo:hi] + guard_f * conf_feat
                gate_out[lo:hi] = gate
                sig_g = gate.sigmoid()
                lam_out[lo:hi] = torch.where(es, sig_g, 0.0)

                nz = es & (ms > 0.0)
                safe_m = torch.where(nz, ms, 1.0)
                lm = -base_nll + torch.where(es, F.logsigmoid(-gate), 0.0)
                copy_term = (F.logsigmoid(gate) + safe_m.log()).masked_fill(~nz, -torch.inf)
                mix_nll = (-torch.logaddexp(lm, copy_term)) * vs_f

                z_ex = (lse - z_floor).clamp_min(0.0) if z_coef else torch.zeros_like(lse)
                z_pen = (z_ex.square() * z_coef) * vs_f if z_coef else torch.zeros_like(lse)

                main_acc.add_((mix_nll + z_pen).sum())
                base_acc.add_(base_nll.sum())

                # Exact analytic VJP w.r.t. (logits, pre, mass, guard)
                w_copy = torch.where(nz & vs, (copy_term + mix_nll).exp(), 0.0)
                w_lm = 1.0 - w_copy
                w_ce = (w_lm + anchor_f) * vs_f * inv_valid
                w_z = (2.0 * z_coef * z_ex) * vs_f * inv_valid

                dlogits = probs * (w_ce + w_z).unsqueeze(-1)
                dlogits[idx, safe_y] -= w_ce

                dgate = torch.where(es & vs, (sig_g - w_copy) * inv_valid, 0.0)
                dpre[lo:hi] = dgate
                dmass[lo:hi] = torch.where(nz & vs, -(sig_g * mix_nll.exp()) * inv_valid, 0.0)
                dguard_acc.add_((dgate * conf_feat).sum())

                g_mat = dlogits.bfloat16() if use_bf16 else dlogits
                dh[lo:hi] = (g_mat @ w_mat).float()
                dw.add_((g_mat.T @ xs).float())

            main_loss = main_acc * inv_valid
            base_loss = base_acc * inv_valid
            total_loss = main_loss + anchor_f * base_loss
            info = torch.stack((main_loss, base_loss))

        ctx.save_for_backward(
            dh.view_as(hidden),
            dw,
            dpre.view(shape),
            dmass.view(shape),
            dguard_acc.view_as(guard),
        )
        ctx.mark_non_differentiable(info, peak_out, gate_out, lam_out)
        return total_loss, info, peak_out.view(shape), gate_out.view(shape), lam_out.view(shape)

    @staticmethod
    def backward(ctx, grad, *_):
        dh, dw, dpre, dmass, dguard = ctx.saved_tensors
        g = grad.float()
        return dh * g, dw * g, None, dpre * g, dmass * g, None, dguard * g, None, None, None, None


def e1_linear_ce_fast(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    ptr: dict,
    anchor: torch.Tensor,
    *,
    z_floor: float = E1_Z_FLOOR,
    z_coef: float = E1_Z_COEF,
    chunk: int = 2048,
):
    """Drop-in fast zero-recompute Linear+CopyCE implementing E1 excess hinge z_loss."""
    mass_t = ptr["target_mass_tensor"] if "target_mass_tensor" in ptr else v11_core.target_mass(ptr, labels)
    ptr["target_mass"] = mass_t.detach()
    loss, info, peak, gate_logit, lam = _E1LinearCopyCE.apply(
        hidden,
        weight,
        labels,
        ptr["pre_gate"],
        mass_t,
        ptr["enabled"],
        ptr["guard_weight"],
        anchor,
        float(z_floor),
        float(z_coef),
        int(chunk),
    )
    ptr.update(log_p_max=peak, gate_logit=gate_logit, lam=lam)
    return loss, info


# ---------------------------------------------------------------------------
# E2: AdaSemReg (Softplus Hinge + Active-Gate Reader Weighting + Gentle b1/b2)
# ---------------------------------------------------------------------------

class AdaFastSIGRegFn(torch.autograd.Function):
    """E2 AdaSemReg: chunked analytic-backward ECF SIGReg with softplus hinge & reader weights.

    Zero host syncs, static projection shape, O(G*K*M) saved state.
    """

    @staticmethod
    def forward(ctx, x, mask, A, t, target, wt, group_weights, floor: float, beta_h: float, chunk: int):
        G, N, _D = x.shape
        M = A.size(-1)
        K = t.size(0)
        m = mask.float()
        denom = m.sum().clamp_min(1.0)
        t_view = t.view(1, K, 1, 1)

        ecf_r = x.new_zeros((G, K, M), dtype=torch.float32)
        ecf_i = x.new_zeros((G, K, M), dtype=torch.float32)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            p = torch.bmm(x[:, s:e, :].float(), A)
            mc = m[s:e].view(1, 1, e - s, 1)
            th = t_view * p.unsqueeze(1)
            ecf_r.add_((th.cos() * mc).sum(dim=2))
            ecf_i.add_((th.sin() * mc).sum(dim=2))

        ecf_r.div_(denom)
        ecf_i.div_(denom)
        dr = ecf_r - target.view(1, K, 1)
        di = ecf_i
        per_g = ((dr.square() + di.square()) * wt.view(1, K, 1)).sum(dim=1).mean(dim=1)
        u = (per_g - floor) / beta_h
        phi = beta_h * F.softplus(u)
        dphi = torch.sigmoid(u)
        loss = (phi * group_weights).sum()
        ctx.save_for_backward(x, m, A, t, wt, dr, di, group_weights * dphi, denom)
        ctx.chunk = chunk
        return loss, per_g.detach()

    @staticmethod
    def backward(ctx, grad_loss, _):
        x, m, A, t, wt, dr, di, gw_dphi, denom = ctx.saved_tensors
        G, N, _D = x.shape
        M = A.size(-1)
        K = t.size(0)
        chunk = ctx.chunk
        t_view = t.view(1, K, 1, 1)

        scale = (grad_loss.float() * (2.0 / M) / denom) * gw_dphi
        w_t = (wt * t).view(1, K, 1)
        coeff_r = (dr * w_t * scale.view(G, 1, 1)).unsqueeze(2)
        coeff_i = (di * w_t * scale.view(G, 1, 1)).unsqueeze(2)

        dx = torch.empty_like(x)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            p = torch.bmm(x[:, s:e, :].float(), A)
            th = t_view * p.unsqueeze(1)
            dp = (coeff_i * th.cos() - coeff_r * th.sin()).sum(dim=1)
            dp.mul_(m[s:e].view(1, e - s, 1))
            dx[:, s:e, :] = torch.bmm(dp, A.mT).to(x.dtype)
        return dx, None, None, None, None, None, None, None, None, None


def ada_sigreg(
    sigreg_mod: v28_sigreg.MaskedSIGReg,
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    group_weights: torch.Tensor,
    *,
    num_slices: int = E2_SLICES,
    floor: float = E2_FLOOR,
    beta_h: float = E2_BETA_HINGE,
    step_seed: int = 1,
    salt: int = 1,
    chunk: int = E2_CHUNK,
    stride: int = E2_STRIDE,
) -> tuple[torch.Tensor, torch.Tensor]:
    if stride > 1 and x.size(1) >= stride * 64:
        off = (step_seed * 131 + salt * 17) % stride
        x = x[:, off::stride, :].contiguous()
        valid_mask = valid_mask[off::stride].contiguous()
    G, _N, D = x.shape
    g = torch.Generator(device=x.device).manual_seed((step_seed * 1000003 + salt * 7919) & 0x7FFFFFFF)
    A = F.normalize(torch.randn(G, D, num_slices, generator=g, device=x.device, dtype=torch.float32), p=2, dim=1)
    return AdaFastSIGRegFn.apply(
        x,
        valid_mask,
        A,
        sigreg_mod.t,
        sigreg_mod.target,
        sigreg_mod.wt,
        group_weights.to(device=x.device, dtype=torch.float32),
        float(floor),
        float(beta_h),
        int(chunk),
    )


def compute_e2_group_weights(model) -> torch.Tensor:
    """Compute stop-grad active-gate reader weights normalized to sum to 1 across 2*H groups/reader."""
    w_r = (model.reader_gate_ema / 0.015).clamp(0.20, 1.50).detach()
    w_norm = w_r / w_r.sum().clamp_min(1e-8)
    per_reader_groups = 2 * model.c.sem_heads
    return (w_norm / float(per_reader_groups)).repeat_interleave(per_reader_groups)


@torch.no_grad()
def commit_e2_readers(readers: nn.ModuleDict, slots: dict[str, torch.Tensor], valid: torch.Tensor) -> None:
    """E2 bias preservation: softer b1/b2 decay coeff 0.012 when b_std < 0.8 (else 0.025)."""
    if not readers or not all(r.training for r in readers.values()):
        return
    usage = {name: reader.usage(slots[name], valid) for name, reader in readers.items()}
    pooled = tuple(torch.stack([pair[j] for pair, _ in usage.values()]).mean(0) for j in (0, 1))
    for name, reader in readers.items():
        counts, denom = usage[name]
        blended = tuple(0.75 * local + 0.25 * all_reads for local, all_reads in zip(counts, pooled))
        present = denom > 0
        for count, bias, ema in zip(blended, (reader.b1, reader.b2), (reader.ema1, reader.ema2), strict=True):
            relative = count * (reader.c.sem_side / denom.clamp_min(1.0)) - 1.0
            ema.lerp_(relative.clamp(-1.0, 4.0), 0.15 * present.float())
            b_std = bias.float().std(dim=-1, keepdim=True, unbiased=False)
            coeff = torch.where(b_std < 0.8, 0.012, 0.025)
            updated = bias - coeff * (2.0 * ema).tanh()
            bias.copy_(torch.where(present, (updated - updated.mean(-1, keepdim=True)).clamp(-6.0, 6.0), bias))


# ---------------------------------------------------------------------------
# V2: StreamMatchedSem — Per-Head RMSNorm(v), Zero-Capable Sharpness Gate,
#     Pre-Gate Weight-Calibrated Stream-RMS-Matched Dual-Stream Write
# ---------------------------------------------------------------------------

class V2Semantic(v11_semantic.Semantic):
    """V2_StreamMatchedSem: solves the 10.3x depth crush and 5.5x x0/x1 broadcast shock."""

    def __init__(self, c, mode: str = "xor"):
        super().__init__(c, mode)
        h, v = c.sem_heads, c.sem_value
        del self.read, self.gate
        self.read_w = nn.Parameter(torch.ones(h, v))
        self.gate_ctx = v11_core.Linear(c.d, h, bias=False)
        self.gate_r = nn.Parameter(torch.empty(h, v))
        self.w_sharp = nn.Parameter(torch.full((h,), 0.25))
        self.gate_b = nn.Parameter(torch.full((h,), -1.0))
        self.stream_scale = nn.Parameter(torch.tensor([-1.73, -2.20], dtype=torch.float32))
        nn.init.normal_(self.gate_ctx.weight, std=0.01)
        nn.init.normal_(self.gate_r, std=0.01)

    def _epilogue_scaled(self, h, z, r_raw, prob, idx, info):
        r_h = (r_raw / r_raw.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()) * self.read_w.float()
        p_d = prob.detach()
        sharp_h = (1.0 + (p_d * p_d.clamp_min(1e-7).log()).sum(-1) / math.log(float(self.top))).clamp(0.0, 1.0)
        logits_h = (
            self.gate_ctx(z.to(h.dtype)).float()
            + (r_h * self.gate_r.float()).sum(-1)
            + self.w_sharp.float() * sharp_h
            + self.gate_b.float()
        )
        g_h = v11_core.gate_sigmoid(self, logits_h)
        y = self.out((g_h.unsqueeze(-1) * r_h).flatten(-2).to(h.dtype)).float()
        rho_out = (self.out.weight.detach().float().square().sum() / float(self.c.d)).add(1e-6).sqrt()
        weights = prob.detach()
        if self.training:
            idx, permutation = idx.sort(dim=-1)
            weights = weights.gather(-1, permutation)
        info.update(
            slots=idx,
            probs=weights,
            gate=g_h.detach().mean(-1),
            gate_heads=g_h.detach(),
        )
        return y / rho_out

    def _read_and_write(self, h, info, bank, replay=None, layer=None):
        z, idx, prob, _ = self.route(h, bank, replay, layer)
        v = bank.values(idx + self.offset)
        r_raw = (v * prob[..., None]).sum(-2).float()
        return self._epilogue_scaled(h, z, r_raw, prob, idx, info)

    def forward(self, h, info, bank, replay=None, layer=None, dynamic=None, ids=None, cache=None):
        scaled_y = self._read_and_write(h, info, bank, replay, layer)
        sigma = h.detach().float().pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
        alpha = 0.35 * torch.sigmoid(self.stream_scale.float()).mean()
        return h + (alpha * sigma * scaled_y).to(h.dtype)

    def forward_streams(self, streams, h, info, bank, replay=None, layer=None, dynamic=None, ids=None, cache=None):
        scaled_y = self._read_and_write(h, info, bank, replay, layer)
        sigma = streams.detach().float().pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
        alpha = (0.35 * torch.sigmoid(self.stream_scale.float())).view(1, 1, 2, 1)
        return streams + (alpha * sigma * scaled_y.unsqueeze(-2)).to(streams.dtype)


# ---------------------------------------------------------------------------
# V3: DualBandEngram — 5x Bigram + 2x Trigram + 1x Skip-2 + RMS Dual-Band Gate
# ---------------------------------------------------------------------------

class V3DualBandStatic(v25_arms.SkipHashStatic):
    """V3_DualBandEngram: 5x bi + 2x tri + 1x skip2, RMS-norm 2-output gate, stream-RMS write."""

    def __init__(self, c):
        super().__init__(c)
        self.gates = nn.ModuleList(v11_core.Linear(c.d, 2) for _ in c.static_layers)
        self.gate_m = nn.Parameter(torch.empty(len(c.static_layers), 2 * c.mem))
        self.stream_scale = nn.Parameter(torch.tensor([[-0.70, -1.39], [-1.61, -2.20]], dtype=torch.float32))
        nn.init.normal_(self.gate_m, std=0.01)
        for g in self.gates:
            with torch.no_grad():
                g.bias.copy_(torch.tensor([-1.5, -2.5], dtype=g.bias.dtype))

    def forward(self, a, b, z, draw=None):
        bi_in = torch.stack((b, z), -1)
        skip_in = torch.stack((a, z), -1)
        tri_in = torch.stack((a, b, z), -1)
        idx0 = torch.stack(
            [
                v25_arms.hash_ngram_seeded(bi_in, self.c.bi, s, m, mx) + slot * self.c.bi
                for s, m, mx, slot in v25_arms._HASH_SPEC_0
            ],
            dim=-1,
        )
        idx1 = torch.stack(
            [
                v25_arms.hash_ngram_seeded(
                    bi_in if slot == 0 else (skip_in if slot == 3 else tri_in),
                    self.c.tri,
                    s,
                    m,
                    mx,
                )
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

    def _compute_scaled_write(self, h, mem, index: int):
        z_h = F.rms_norm(h.float(), (self.c.d,), eps=1e-5)
        rho_tab = 0.5 * (
            self.tables[0].weight.detach().float().square().mean().add(1e-8).sqrt()
            + self.tables[1].weight.detach().float().square().mean().add(1e-8).sqrt()
        )
        m_f = mem.float()
        m_tilde = m_f / rho_tab
        band_split = 5 * (self.c.mem // 4)
        m_a, m_b = m_f[..., :band_split], m_f[..., band_split:]
        mt_a, mt_b = m_tilde[..., :band_split], m_tilde[..., band_split:]
        gm_a = self.gate_m[index, :band_split].float()
        gm_b = self.gate_m[index, band_split:].float()
        logits = self.gates[index](z_h.to(h.dtype)).float() + torch.stack(
            ((mt_a * gm_a).sum(-1), (mt_b * gm_b).sum(-1)), dim=-1
        )
        g_bi, g_tri = v11_core.gate_sigmoid(self, logits).unbind(-1)
        m_gated = torch.cat((g_bi.unsqueeze(-1) * m_a, g_tri.unsqueeze(-1) * m_b), dim=-1)
        y = self.out[index](m_gated.to(h.dtype)).float()
        rho_out = (self.out[index].weight.detach().float().square().sum() / float(self.c.d)).add(1e-6).sqrt()
        return y / (rho_out * rho_tab)

    def inject(self, h, mem, index: int):
        scaled_y = self._compute_scaled_write(h, mem, index)
        sigma = h.detach().float().pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
        alpha = 0.60 * torch.sigmoid(self.stream_scale[index].float()).mean()
        return h + (alpha * sigma * scaled_y).to(h.dtype)

    def inject_streams(self, streams, h, mem, index: int):
        scaled_y = self._compute_scaled_write(h, mem, index)
        sigma = streams.detach().float().pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
        alpha = (0.60 * torch.sigmoid(self.stream_scale[index].float())).view(1, 1, 2, 1)
        return streams + (alpha * sigma * scaled_y.unsqueeze(-2)).to(streams.dtype)


# ---------------------------------------------------------------------------
# V4: MultiAnchorValRoute — Ephemeral V0 + V3 + V6 Value Routing & Non-Self DepthRoute
# ---------------------------------------------------------------------------

class V4DepthRoute(v11_core.DepthRoute):
    """V4_MultiAnchorValRoute: convex per-KV-head anchor blending over ephemeral V0/V3/V6."""

    def __init__(self, c, layer_idx: int):
        super().__init__(c)
        n_anchors = sum(1 for a in V4_ANCHOR_LAYERS if a < layer_idx)
        if n_anchors >= 2:
            init = torch.full((c.kv, n_anchors), -1.0, dtype=torch.float32)
            init[:, 0] = 2.0
            self.value_anchor_logits = nn.Parameter(init)

    def blend_anchors(self, value_anchors, *, dtype=None, stable: bool = False):
        anchors = value_anchors if isinstance(value_anchors, tuple) else (value_anchors,)
        if len(anchors) == 1:
            return anchors[0]
        w = self.value_anchor_logits.float().softmax(-1)
        stacked = torch.stack(anchors, dim=0)
        if stable:
            return (w.double().t()[:, None, :, None, None] * stacked.double()).sum(0)
        out_dtype = anchors[0].dtype if dtype is None else dtype
        return (w.to(out_dtype).t()[:, None, :, None, None] * stacked).sum(0).to(out_dtype)

    def mix_values(self, v, value_anchors):
        stable = v11_core.stable_cpu(self, v)
        v_ref = self.blend_anchors(value_anchors, dtype=v.dtype, stable=stable)
        if stable:
            mix = self.value_logits.double().sigmoid().view(1, -1, 1, 1)
            return torch.lerp(v.double(), v_ref.double(), mix).float()
        mix = self.value_logits.sigmoid().to(v.dtype).view(1, -1, 1, 1)
        return torch.lerp(v, v_ref.to(v.dtype), mix)


def _v4_block_attention(self, z, rope, allowed, cache, i, value0, route):
    c = self.c
    q = self.q(z).unflatten(-1, (c.heads, c.head))
    k, v = self.kv(z).unflatten(-1, (2, c.kv, c.head)).unbind(2)
    q = self.rotate(self.qn(q).to(v.dtype), rope).transpose(1, 2)
    k = self.rotate(self.kn(k).to(v.dtype), rope).transpose(1, 2)
    v = v.transpose(1, 2)
    if i == 0:
        value0 = (v,)
    else:
        if route is not None:
            v = route.mix_values(v, value0)
        if i in V4_ANCHOR_LAYERS:
            value0 = (*value0, v)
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


# ---------------------------------------------------------------------------
# V5: BilinearCopyVerify — Zero-FLOP, Zero-h_lm-Write Full-Rank Copy Verification
# ---------------------------------------------------------------------------

class V5DualCopyDoc(v25_arms.DualCopyDoc):
    """V5_BilinearCopyVerify: per-head bilinear query-context verification + cross-head agreement."""

    def __init__(self, c):
        super().__init__(c)
        self.use_v5 = True
        self.w_ver = nn.Parameter(torch.ones(2, 32))
        self.w_agr = nn.Parameter(torch.ones(32))
        self.v_gate = nn.Parameter(torch.full((2,), 1e-3))
        self.v_mix = nn.Parameter(torch.full((2,), 1e-3))
        self.v_agr_gate = nn.Parameter(torch.tensor(1e-3))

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

        present_f = present.float()
        c0_hat = F.rms_norm(ctxs[0].float(), (32,), eps=1e-5)
        c1_hat = F.rms_norm(ctxs[1].float(), (32,), eps=1e-5)
        inv_sqrt_d = 1.0 / math.sqrt(32.0)
        phi0 = present_f * inv_sqrt_d * (self.w_ver[0].float() * q[:, :, 0].float() * c0_hat).sum(-1)
        phi1 = present_f * inv_sqrt_d * (self.w_ver[1].float() * q[:, :, 1].float() * c1_hat).sum(-1)
        psi = present_f * inv_sqrt_d * (self.w_agr.float() * c0_hat * c1_hat).sum(-1)

        mix_logit = (
            mix_base
            + self.u_cmp[0] * (peaks[0] - peaks[1])
            + self.u_cmp[1] * (sharps[0] - sharps[1])
            + self.u_cmp[2] * (lifts[0] - lifts[1])
            + self.v_mix[0].float() * phi0
            - self.v_mix[1].float() * phi1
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
            + pi0 * (self.v_gate[0].float() * phi0)
            + pi1 * (self.v_gate[1].float() * phi1)
            + self.v_agr_gate.float() * psi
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


# ---------------------------------------------------------------------------
# Unified Kora v3.0 Model Features, Objective & Builder
# ---------------------------------------------------------------------------

def _reinit_ffn_v30(block, new_width: int, seed: int) -> None:
    """Variance-preserving FrontierBlock FFN reinitialization for both dense and MoE blocks."""
    d = block.c.d
    routed_active = (
        getattr(block.experts, "top_k", 2) * block.experts.up.size(1) if block.experts is not None else 0
    )
    scale = math.sqrt(2304.0 / (new_width + routed_active))
    std = 0.02 / math.sqrt(2 * block.c.layers) * scale
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        block.up = v11_core.Linear(d, new_width, bias=False)
        block.down = v11_core.Linear(new_width, d, bias=False)
        nn.init.normal_(block.down.weight, std=std)
    block.c = replace(block.c, ff=new_width)


def _v30_model_features(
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
    collect_sem: bool = False,
):
    flags = self.v30_flags
    use_v2 = "v2" in flags
    use_v3 = "v3" in flags
    use_v4 = "v4" in flags

    if cache is not None:
        cache.make_room(ids)
    a, b = v11_core.history_ids(ids, cache)
    rel, allowed = (
        prepared
        if prepared is not None
        else v11_core.masks(ids, cache, isolated, None if cache is not None else self.pack_documents)
    )
    rope = tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())
    x = self.emb(ids)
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
    spheres = [] if collect_sem else None
    x = v11_frontier.seed_streams(x, self.streams)

    for i, block in enumerate(self.layers):
        h = before = v11_frontier.read_streams(x)
        new_anchor = None
        if i % self.c.depth_stride == 0:
            new_anchor = F.rms_norm(h.float(), (self.c.d,), eps=1e-5).unsqueeze(-2)
            if not use_v4:
                bank = new_anchor if bank is None else torch.cat((bank, new_anchor), -2)
        route = None
        if i:
            route = self.depth[str(i)]
            h, info["depth"][str(i)] = route(h, bank)
        if use_v4 and new_anchor is not None:
            bank = new_anchor if bank is None else torch.cat((bank, new_anchor), -2)

        key = str(i)
        if use_v2 or use_v3:
            x = x + (h - before).unsqueeze(-2)
            if i in self.c.static_layers:
                h_in = v11_frontier.read_streams(x)
                idx_s = self.c.static_layers.index(i)
                if use_v3:
                    x = self.memory.inject_streams(x, h_in, mem, idx_s)
                else:
                    h_out = self.memory.inject(h_in, mem, idx_s)
                    x = x + (h_out - h_in).unsqueeze(-2)
            if key in self.semantic:
                reader = self.semantic[key]
                h_in = v11_frontier.read_streams(x)
                if spheres is not None:
                    spheres.extend(v28_sigreg.collect_sem_query_spheres(reader, h_in))
                detail = {}
                if use_v2:
                    x = reader.forward_streams(x, h_in, detail, self.bank, replay, key, None, ids, cache)
                else:
                    h_out = reader(h_in, detail, self.bank, replay, key, None, ids, cache)
                    x = x + (h_out - h_in).unsqueeze(-2)
                info["semantic"][key] = detail
                if addresses_only and i == self.c.readers[-1]:
                    return None, info
        else:
            if i in self.c.static_layers:
                h = self.memory.inject(h, mem, self.c.static_layers.index(i))
            if key in self.semantic:
                reader = self.semantic[key]
                if spheres is not None:
                    spheres.extend(v28_sigreg.collect_sem_query_spheres(reader, h))
                detail = {}
                h = reader(h, detail, self.bank, replay, key, None, ids, cache)
                info["semantic"][key] = detail
                if addresses_only and i == self.c.readers[-1]:
                    return None, info
            x = x + (h - before).unsqueeze(-2)

        x, value0, details = block(x, rope, allowed, cache, i, value0, route, rel, trial=trial)
        if details is not None:
            info["moe"][key] = details

    if addresses_only:
        return None, info

    x0, x1 = x.unbind(-2)
    h_fin = self.backout_beta * x0 + (1.0 - self.backout_beta) * x1
    rms = h_fin.float().square().mean(-1, keepdim=True).add(1e-5).sqrt()
    h_lm = self.final(h_fin - rms * (self.backout_lam.view(1, 1, 3, 1) * bank[..., 1:4, :]).sum(-2))
    info["pointer"] = self.pointer(h_lm, ids, a, b, allowed, cache, None if draws is None else draws[1])
    if spheres is not None:
        info["spheres"] = torch.cat(spheres, dim=0)
    if cache is not None:
        cache.pos += ids.size(1)
    if replay is not None:
        info["address_replays"] = int(getattr(replay, "calls", 0))
    return h_lm, info


def _v30_model_objective(
    self,
    x,
    y,
    isolated=None,
    prepared=None,
    *,
    trial=False,
    draws=None,
    step: int | None = None,
    steps: int | None = None,
    step_seed: int | None = None,
):
    flags = self.v30_flags
    use_e1 = "e1" in flags
    use_e2 = "e2" in flags

    lam_sem = 0.0
    if use_e2 and self.training and len(self.semantic) > 0:
        if step is not None and steps is not None:
            lam_sem = e2_sem_lambda(step, steps)
        else:
            lam_sem = E2_LAM_MAX

    h, info = self.features(
        x,
        isolated=isolated,
        prepared=prepared,
        trial=trial,
        draws=draws,
        collect_sem=(lam_sem > 0.0),
    )
    labels = y.masked_fill(y == v11_core.BOS, -100)
    if use_e1 and self.training:
        mix, base, penalty = e1_likelihood(
            h,
            self.emb.weight[: v11_core.V],
            labels,
            info["pointer"],
            self.c.chunk_tokens,
            z_floor=E1_Z_FLOOR,
            z_coef=E1_Z_COEF,
        )
    else:
        mix, base, penalty = v11_core.likelihood(
            h,
            self.emb.weight[: v11_core.V],
            labels,
            info["pointer"],
            self.c.chunk_tokens,
            z_loss=self.c.z_loss if self.training else 0.0,
        )
    valid = labels >= 0
    n = valid.sum().clamp_min(1)
    main = (mix + penalty).sum() / n
    raw_anchor = base.sum() / n
    ce_loss = main + self.anchor_buf * raw_anchor

    sr_stats = {}
    total_loss = ce_loss
    if lam_sem > 0.0:
        spheres = info.pop("spheres")
        valid_mask = (x != v11_core.BOS).reshape(-1).float()
        seed_val = (1 if step is None else step) if step_seed is None else step_seed
        group_weights = compute_e2_group_weights(self)
        l_sem, pg_sem = ada_sigreg(
            self.sigreg,
            spheres,
            valid_mask,
            group_weights,
            num_slices=E2_SLICES,
            floor=E2_FLOOR,
            beta_h=E2_BETA_HINGE,
            step_seed=seed_val,
            salt=1,
            chunk=E2_CHUNK,
            stride=E2_STRIDE,
        )
        total_loss = ce_loss + lam_sem * l_sem
        sr_stats["pg_sem"] = pg_sem
        sr_stats["l_sem"] = l_sem.detach()
        sr_stats["lam_sem"] = lam_sem

    info["ce_loss"] = ce_loss.detach()
    info["loss_parts"] = torch.stack((main, raw_anchor)).detach()
    info["draft_losses"] = main.new_empty(0)
    info["sr_stats"] = sr_stats
    return total_loss, info


def build_v30_model(
    arm_token: str,
    seed: int = SEED,
    *,
    tokenizer_path: str | Path | None = None,
) -> v11_models.Model:
    """Build any full-scale 103.8M / A56.6M Kora v3.0 arm cleanly on top of Kora v2.7."""
    canon, flags = resolve_v30_arm(arm_token)
    m = v27_arms.build_v27_model(V27_BASE_TOKEN, seed=seed, tokenizer_path=tokenizer_path)
    m.arena_name = canon
    m.v30_flags = flags
    m.v27_flags = V27_BASE_FLAGS
    m.v26_flags = frozenset(("j3",))

    # 1. Exact additive FFN width deltas across V1, V2, V3 (V4 & V5 take 0 FFN trims)
    width_delta: dict[int, int] = {}
    if "v1" in flags:
        for layer_i, delta in V1_WIDTH_DELTAS.items():
            width_delta[layer_i] = width_delta.get(layer_i, 0) + delta
    if "v2" in flags:
        width_delta[5] = width_delta.get(5, 0) - 4
    if "v3" in flags:
        width_delta[6] = width_delta.get(6, 0) - 1

    for layer_i, delta in sorted(width_delta.items()):
        if delta == 0:
            continue
        blk = m.layers[layer_i]
        new_ff = blk.c.ff + delta
        if not 64 <= new_ff <= 2304:
            raise ValueError(f"FFN width out of Pass-4 bounds [64, 2304] at L{layer_i}: {new_ff}")
        _reinit_ffn_v30(blk, new_ff, (seed + 98100 + layer_i) % 2**63)

    # 2. V2: StreamMatchedSem (preserving pre, query, log_tau, out initial weights)
    if "v2" in flags:
        new_sem = nn.ModuleDict()
        for r_key, old_r in m.semantic.items():
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((seed + 98200 + int(r_key)) % 2**63)
                vr = V2Semantic(m.c, "xor")
            with torch.no_grad():
                vr.pre.load_state_dict(old_r.pre.state_dict())
                vr.query.load_state_dict(old_r.query.state_dict())
                vr.log_tau.copy_(old_r.log_tau)
                vr.out.load_state_dict(old_r.out.state_dict())
            new_sem[r_key] = vr
        m.semantic = new_sem

    # 3. V3: DualBandEngram (preserving tables and out initial weights)
    if "v3" in flags:
        old_mem = m.memory
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((seed + 98300) % 2**63)
            new_mem = V3DualBandStatic(m.c)
        with torch.no_grad():
            for nt, ot in zip(new_mem.tables, old_mem.tables, strict=True):
                nt.weight.copy_(ot.weight)
            for no, oo in zip(new_mem.out, old_mem.out, strict=True):
                no.weight.copy_(oo.weight)
        m.memory = new_mem

    # 4. V4: MultiAnchorValRoute (ephemeral V0+V3+V6 + non-self DepthRoute at L3/L6/L9)
    if "v4" in flags:
        new_depth = nn.ModuleDict()
        for i in range(1, m.c.layers):
            key = str(i)
            old_r = m.depth[key]
            vr = V4DepthRoute(m.c, i)
            with torch.no_grad():
                vr.query.copy_(old_r.query)
                vr.identity_logit.copy_(old_r.identity_logit)
                vr.value_logits.copy_(old_r.value_logits)
            new_depth[key] = vr
        m.depth = new_depth
        for blk in m.layers:
            blk.attention = types.MethodType(_v4_block_attention, blk)

    # 5. V5: BilinearCopyVerify (preserving all base DualCopyDoc weights)
    if "v5" in flags:
        old_ptr = m.pointer
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((seed + 98500) % 2**63)
            new_ptr = V5DualCopyDoc(m.c)
        with torch.no_grad():
            for attr in ("q", "k", "v", "gate", "head_ctrl"):
                getattr(new_ptr, attr).load_state_dict(getattr(old_ptr, attr).state_dict())
            for attr in (
                "qn_w",
                "kn_w",
                "log_scale",
                "beta1",
                "beta2",
                "confidence",
                "w_sharp",
                "u_cmp",
                "self_bias_1",
            ):
                getattr(new_ptr, attr).copy_(getattr(old_ptr, attr))
            new_ptr.witness.load_state_dict(old_ptr.witness.state_dict())
        m.pointer = new_ptr

    # 6. Disjoint FoldedNorm compensation across layer.post (L10 keeps V27's 19 untouched)
    delta_folds = {
        3: 84 if "v4" in flags else 0,
        4: 270 if "v2" in flags else 0,
        5: 269 if "v2" in flags else 0,
        6: 6 if "v3" in flags else 0,
        11: 101 if "v5" in flags else 0,
    }
    for layer_i, df in delta_folds.items():
        if df > 0:
            cur = int(getattr(m.layers[layer_i].post, "folded", 0))
            total = cur + df
            if not 0 < total < m.c.d:
                raise ValueError(f"FoldedNorm out of range at L{layer_i}: {total}")
            v26_arms._apply_exact_folded_norm(m.layers[layer_i], total)

    # 7. E2 AdaSemReg runtime buffers (zero learnable parameters, non-persistent for clean export)
    if "e2" in flags and len(m.semantic) > 0:
        m.register_buffer("reader_gate_ema", torch.full((len(m.semantic),), 0.015, dtype=torch.float32), persistent=False)
        m.sigreg = v28_sigreg.MaskedSIGReg(knots=E2_KNOTS, t_max=3.0)
    else:
        m.sigreg = None

    # 8. Bind unified v3.0 features, objective, and bias commit hooks
    m.features = types.MethodType(_v30_model_features, m)
    m.objective = types.MethodType(_v30_model_objective, m)
    v26_arms._patch_bias_rate_commit(m)
    m.cache_dtype = m.cache_dtype
    m.configure_dispatch("tiled")
    return m


# ---------------------------------------------------------------------------
# Census, Geometry Probe & Diagnostics
# ---------------------------------------------------------------------------

def v30_census(model: v11_models.Model) -> dict:
    stored = sum(p.numel() for p in model.parameters())
    routed_inactive = 0
    for i in model.sites:
        e = model.layers[i].experts
        n_exp = e.up.size(0)
        routed_inactive += (e.up.numel() + e.down.numel()) * (n_exp - 2) // n_exp
    active = stored - routed_inactive
    kv_main = model.c.layers * 2 * model.c.kv * model.c.head * model.c.context * 2
    kv_copy = 2 * 64 * model.c.context * 2
    folded = {
        str(i): int(getattr(blk.post, "folded", 0))
        for i, blk in enumerate(model.layers)
        if getattr(blk.post, "folded", 0) > 0
    }
    return dict(
        stored=stored,
        active=active,
        kv_main=kv_main,
        kv_copy=kv_copy,
        kv_total=kv_main + kv_copy,
        widths=[blk.c.ff for blk in model.layers],
        folded_post=folded,
    )


def _sem_probe_row(rd, h, bank, sr, valid, layer_i: int) -> dict:
    c = rd.c
    z = rd.pre(h.float())
    q = rd.query(z).reshape(-1, c.sem_heads, 2, c.sem_key).transpose(0, 1)
    qa, qb = F.normalize(q, dim=-1, eps=1e-8).unbind(2)
    tau = rd.log_tau.clamp(math.log(2.0), math.log(32.0)).exp()[:, None, None]
    left = torch.bmm(qa, F.normalize(bank.k1, dim=-1).mT) * tau
    top1_nobias = left.argmax(-1)
    top1_bias = (left + rd.b1[:, None]).argmax(-1)
    agree = float((top1_nobias == top1_bias).float().mean().item())
    uniq_nb = float(sum(len(top1_nobias[hh].unique()) for hh in range(c.sem_heads)) / c.sem_heads)
    scale = math.sqrt(float(c.sem_key))
    _, sr_heads = sr(
        torch.cat((qa * scale, qb * scale), dim=0),
        valid,
        num_slices=64,
        floor=0.0,
        step_seed=777,
        salt=layer_i + 1,
    )
    pr_list, mue_list = [], []
    for hh in range(c.sem_heads):
        u = qa[hh] * scale
        mu = u.mean(0)
        mue = float((mu.square().sum() / u.square().mean(0).sum().clamp_min(1e-12)).item())
        sv = torch.linalg.svdvals(u.cpu())
        ev = sv.square()
        pr_list.append(round(float((ev.sum().square() / ev.square().sum().clamp_min(1e-12)).item()), 2))
        mue_list.append(round(100.0 * mue, 1))
    return dict(
        head_sr_mean=round(float(sr_heads.mean().item()), 4),
        head_sr_max=round(float(sr_heads.max().item()), 4),
        head_pr_raw=pr_list,
        head_mue_pct=mue_list,
        score_tok_std=round(float(left.std(dim=1).mean().item()), 4),
        bias_b1_std=round(float(rd.b1.std().item()), 4),
        bias_b1_max=round(float(rd.b1.abs().max().item()), 3),
        top1_agree_pct=round(100.0 * agree, 1),
        uniq_top1_nobias=round(uniq_nb, 1),
    )


@torch.no_grad()
def v30_geometry_probe(model: v11_models.Model, x_ids: torch.Tensor) -> dict:
    """Deterministic geometry audit supporting V27_Base and all Wave 14 E1-E5 / V1-V5 arms."""
    was_train = model.training
    model.eval()
    flags = getattr(model, "v30_flags", frozenset())
    use_v2 = "v2" in flags
    use_v3 = "v3" in flags
    use_v4 = "v4" in flags
    dev = next(model.parameters()).device
    x_ids = x_ids.to(dev)
    c = model.c
    sr = v28_sigreg.MaskedSIGReg(knots=17, t_max=3.0).to(dev)
    valid = (x_ids != v11_core.BOS).reshape(-1).float()

    a_id, b_id = v11_core.history_ids(x_ids, None)
    rel, allowed = v11_core.masks(x_ids, None, None)
    rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
    streams = v11_frontier.seed_streams(model.emb(x_ids), model.streams)
    mem = model.memory(a_id, b_id, x_ids, None)

    anchors, sem_report = {}, {}
    value0 = checkpoints = None
    for i, block in enumerate(model.layers):
        h = before = v11_frontier.read_streams(streams)
        new_anchor = None
        if i % c.depth_stride == 0:
            new_anchor = F.rms_norm(h.float(), (c.d,), eps=1e-5).unsqueeze(-2)
            anchors[f"L{i}"] = new_anchor.squeeze(-2).reshape(-1, c.d).clone()
            if not use_v4:
                checkpoints = new_anchor if i == 0 else torch.cat((checkpoints, new_anchor), -2)
        route = None
        if i:
            route = model.depth[str(i)]
            h, _ = route(h, checkpoints)
        if use_v4 and new_anchor is not None:
            checkpoints = new_anchor if i == 0 else torch.cat((checkpoints, new_anchor), -2)

        key = str(i)
        if use_v2 or use_v3:
            streams = streams + (h - before).unsqueeze(-2)
            if i in c.static_layers:
                h_in = v11_frontier.read_streams(streams)
                idx_s = c.static_layers.index(i)
                if use_v3:
                    streams = model.memory.inject_streams(streams, h_in, mem, idx_s)
                else:
                    h_out = model.memory.inject(h_in, mem, idx_s)
                    streams = streams + (h_out - h_in).unsqueeze(-2)
            if key in model.semantic:
                rd = model.semantic[key]
                h_in = v11_frontier.read_streams(streams)
                sem_report[f"L{i}"] = _sem_probe_row(rd, h_in, model.bank, sr, valid, i)
                det = {}
                if use_v2:
                    streams = rd.forward_streams(streams, h_in, det, model.bank, None, key, None, x_ids, None)
                else:
                    h_out = rd(h_in, det, model.bank, None, key, None, x_ids, None)
                    streams = streams + (h_out - h_in).unsqueeze(-2)
                gate = det["gate"].float()
                sem_report[f"L{i}"].update(
                    gate_mean=round(float(gate.mean().item()), 5),
                    gate_p99=round(float(gate.quantile(0.99).item()), 4),
                    gate_max=round(float(gate.max().item()), 4),
                    gate_gt05_pct=round(100.0 * float((gate > 0.05).float().mean().item()), 2),
                )
        else:
            if i in c.static_layers:
                h = model.memory.inject(h, mem, c.static_layers.index(i))
            if key in model.semantic:
                rd = model.semantic[key]
                sem_report[f"L{i}"] = _sem_probe_row(rd, h, model.bank, sr, valid, i)
                det = {}
                h = rd(h, det, model.bank, None, key, None, x_ids, None)
                gate = det["gate"].float()
                sem_report[f"L{i}"].update(
                    gate_mean=round(float(gate.mean().item()), 5),
                    gate_p99=round(float(gate.quantile(0.99).item()), 4),
                    gate_max=round(float(gate.max().item()), 4),
                    gate_gt05_pct=round(100.0 * float((gate > 0.05).float().mean().item()), 2),
                )
            streams = streams + (h - before).unsqueeze(-2)
        streams, value0, _ = block(streams, rope, allowed, None, i, value0, route, rel, trial=False)

    depth_report = {}
    for k in ("L0", "L3", "L6", "L9"):
        a_t = anchors[k]
        _, sr_a = sr(a_t.unsqueeze(0), valid, num_slices=128, floor=0.0, step_seed=777, salt=100 + int(k[1:]))
        mu = a_t.mean(0)
        mue = float((mu.square().sum() / a_t.square().mean(0).sum().clamp_min(1e-12)).item())
        sv = torch.linalg.svdvals(a_t.cpu())
        ev = sv.square()
        pr = float((ev.sum().square() / ev.square().sum().clamp_min(1e-12)).item())
        depth_report[k] = dict(sigreg=round(float(sr_a.item()), 4), mue_pct=round(100.0 * mue, 1), pr_raw=round(pr, 1))

    cross_cos = {
        pair: round(float((F.normalize(anchors[k1], dim=-1) * F.normalize(anchors[k2], dim=-1)).sum(-1).mean().item()), 4)
        for pair, (k1, k2) in (
            ("L0_L3", ("L0", "L3")),
            ("L3_L6", ("L3", "L6")),
            ("L3_L9", ("L3", "L9")),
            ("L6_L9", ("L6", "L9")),
        )
    }
    if was_train:
        model.train()
    return dict(depth=depth_report, cross_cos=cross_cos, semantic=sem_report)


def v30_diagnostics(model: v11_models.Model) -> dict:
    diag = v27_arms.v27_diagnostics(model)
    flags = getattr(model, "v30_flags", frozenset())
    diag["v30_flags"] = sorted(flags)
    with torch.no_grad():
        emb_v = model.emb.weight[: v11_core.V].detach().float()
        mu_e = emb_v.mean(dim=0, keepdim=True)
        e_hat = emb_v - mu_e
        diag["emb_mu_norm"] = round(float(mu_e.norm().item()), 5)
        diag["emb_centered_rms"] = round(float(e_hat.square().mean().sqrt().item()), 5)
        pv = model.pointer.v.weight.detach().float().view(2, 32, -1)
        head_pr = []
        for h_i in (0, 1):
            s2 = torch.linalg.svdvals(pv[h_i].cpu()).square()
            head_pr.append(round(float((s2.sum().square() / s2.square().sum().clamp_min(1e-12)).item()), 3))
        diag["pointer_v_head_pr"] = head_pr
    if "e2" in flags and hasattr(model, "reader_gate_ema"):
        diag["e2_reader_gate_ema"] = [round(float(v), 5) for v in model.reader_gate_ema.detach().cpu().tolist()]
    if "v2" in flags:
        diag["v2_sem"] = {
            k: dict(
                stream_alpha=[round(float(0.35 * torch.sigmoid(x).item()), 5) for x in r.stream_scale.detach().float()],
                gate_b=[round(float(x), 4) for x in r.gate_b.detach().cpu().tolist()],
                w_sharp=[round(float(x), 4) for x in r.w_sharp.detach().cpu().tolist()],
                read_w_mean=round(float(r.read_w.detach().float().mean().item()), 4),
            )
            for k, r in model.semantic.items()
        }
    if "v3" in flags:
        diag["v3_engram"] = dict(
            stream_alpha=[
                [round(float(0.60 * torch.sigmoid(x).item()), 5) for x in row]
                for row in model.memory.stream_scale.detach().float()
            ],
            gate_bias=[[round(float(x), 4) for x in g.bias.detach().cpu().tolist()] for g in model.memory.gates],
        )
    if "v4" in flags:
        diag["v4_val_anchors"] = {
            k: [
                [round(float(v), 4) for v in row]
                for row in r.value_anchor_logits.detach().float().softmax(-1).cpu().tolist()
            ]
            for k, r in model.depth.items()
            if hasattr(r, "value_anchor_logits")
        }
    if "v5" in flags:
        p = model.pointer
        diag["v5_verify"] = dict(
            v_gate=[round(float(x), 5) for x in p.v_gate.detach().cpu().tolist()],
            v_mix=[round(float(x), 5) for x in p.v_mix.detach().cpu().tolist()],
            v_agr_gate=round(float(p.v_agr_gate.detach().cpu().item()), 5),
            w_ver_norm=[round(float(p.w_ver[m].detach().float().norm().item()), 4) for m in (0, 1)],
            w_agr_norm=round(float(p.w_agr.detach().float().norm().item()), 4),
        )
    return diag
