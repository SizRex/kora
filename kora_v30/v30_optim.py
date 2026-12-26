"""Kora v3.0 (Wave 14) Optimizer Factory, Anti-Blowup Ownership & E1-E5 Dynamics.

Guarantees:
1. All new V2-V5 parameters route strictly to `w14_wd01` (1x AdamW, wd=0.015,
   betas=(0.9, 0.95)) or `nodecay` (1x AdamW, wd=0.0, betas=(0.9, 0.95)).
   ZERO new Wave 14 tensors ever enter 8x `control`, 4x `control_vec`, `muon`, or `sinkhorn`.
2. Exact 1-to-1 parameter bijection verified across AdamW + NorMuon + BalancedNesterov.
3. E3 HeadMuon: (2, 32, 512) per-head NorMuon on `pointer.v` ONLY (wd=0.01);
   `bank.values` and `bank.k1/k2/u` stay on exact V27 AdamW.
4. E3 ZClip-4: 4-bucket zero-sync spike-only clipping (`vocab`, `trunk_adam`,
   `ptr_vec`, `hc_route`) with ceiling `min(max(cap, mu + 2*sigma), 1.35*cap)`.
5. E1 + E4 Sinkhorn: E1 pre-centered vocab homeostasis (wd_c=0.006 above rms_E=0.095)
   and E4 per-65K-slice hit-normalized SNR collision decay (wd=0.004 / 0.015).
6. E5 HeadKV-Muon + StreamBalance + ScaleSafeTriSWA: optimizer-only K/V (2x(256,512))
   and Q (8x(64,512)) polar5 split, soft mHC2 0.50 ceiling guard, and 3% [128, 4096] Tri-SWA.
"""

from __future__ import annotations

import math
import sys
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

import v11_core  # noqa: E402
import v11_optim  # noqa: E402
import v25_optim  # noqa: E402
import v26_optim  # noqa: E402
import v27_optim  # noqa: E402

apply_v30_cooldown = v27_optim.apply_v27_cooldown
schedule_factor_v30 = v27_optim.schedule_factor_v27
group_mult_v30 = v27_optim.group_mult_v27
d2_anchor_control_logits_ = v27_optim.d2_anchor_control_logits_


def w14_param_bucket(flags: frozenset[str], name: str) -> str | None:
    """Return strict Wave 14 AdamW bucket ('w14_wd01' or 'nodecay') for new V2-V5 tensors."""
    if "v2" in flags and name.startswith("semantic."):
        if name.endswith((".gate_ctx.weight", ".gate_r")):
            return "w14_wd01"
        if name.endswith((".read_w", ".w_sharp", ".gate_b", ".stream_scale")):
            return "nodecay"
    if "v3" in flags and name.startswith("memory."):
        if (name.startswith("memory.gates.") and name.endswith(".weight")) or name == "memory.gate_m":
            return "w14_wd01"
        if (name.startswith("memory.gates.") and name.endswith(".bias")) or name == "memory.stream_scale":
            return "nodecay"
    if "v4" in flags and name.startswith("depth.") and name.endswith(".value_anchor_logits"):
        return "nodecay"
    if "v5" in flags and name in ("pointer.w_ver", "pointer.w_agr"):
        return "w14_wd01"
    if "v5" in flags and name in ("pointer.v_gate", "pointer.v_mix", "pointer.v_agr_gate"):
        return "nodecay"
    return None


def is_w14_new_param(flags: frozenset[str], name: str) -> bool:
    return w14_param_bucket(flags, name) is not None


def list_w14_new_params(model) -> list[str]:
    flags = getattr(model, "v30_flags", frozenset())
    return [name for name, _ in model.named_parameters() if is_w14_new_param(flags, name)]


# ---------------------------------------------------------------------------
# E1 + E4 Sinkhorn Step (Zero Host Syncs, CPU & CUDA)
# ---------------------------------------------------------------------------

@torch.no_grad()
def sinkhorn_step_v30(
    opt_sink,
    p3_optim=None,
    *,
    use_d1: bool = True,
    use_e1: bool = False,
    use_e4: bool = False,
    vocab_rows: int = v11_core.V,
    snr_k: float = 0.25,
    mean_relax: float = 0.10,
    e1_wd_c: float = 0.006,
    e1_rms_cap: float = 0.095,
    e4_wd_t0: float = 0.004,
    e4_wd_t1: float = 0.015,
) -> None:
    if opt_sink is None:
        return
    if not use_e1 and not use_e4:
        v27_optim.sinkhorn_step_v27(opt_sink, p3_optim, use_d1=use_d1, vocab_rows=vocab_rows, snr_k=snr_k, mean_relax=mean_relax)
        return

    for group in opt_sink.param_groups:
        grp_name = group.get("group", "")
        beta = float(group["momentum"])
        wd = float(group["weight_decay"])
        rate = float(group["lr"]) * float(group["gamma"])
        for idx, p in enumerate(group["params"]):
            if p.grad is None:
                continue
            state = opt_sink.state[p]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                state["step"] = 0
            mom = state["momentum_buffer"]

            if grp_name == "tied_vocab" and p.size(0) >= vocab_rows:
                if use_e1:
                    g_v = p.grad[:vocab_rows].float()
                    g_c = g_v - g_v.mean(dim=0, keepdim=True)
                    rn = torch.linalg.vector_norm(g_c, dim=-1, keepdim=True)
                    tau = snr_k * rn.mean().clamp_min(1e-8)
                    g_scaled = g_c * (rn / (rn + tau))
                    g = torch.cat((g_scaled, p.grad[vocab_rows:].float()), dim=0) if p.size(0) > vocab_rows else g_scaled
                    mom.lerp_(g, 1.0 - beta)
                    look = torch.lerp(g, mom, beta)
                    d = v11_optim.balance_direction(look)
                    w_pre = p.data[:vocab_rows].float()
                    mu_pre = w_pre.mean(dim=0, keepdim=True)
                    e_hat = w_pre - mu_pre
                    rms_e = e_hat.square().mean().clamp_min(1e-12).sqrt()
                    wd_eff = e1_wd_c * (1.0 - e1_rms_cap / rms_e).clamp_min(0.0)
                    d_v = d[:vocab_rows] - d[:vocab_rows].mean(dim=0, keepdim=True)
                    w_new = w_pre - rate * (d_v + wd_eff * e_hat)
                    mu_post = w_new.mean(dim=0, keepdim=True)
                    drift = mu_post - mu_pre
                    w_new = w_new - drift
                    if mean_relax > 0.0:
                        w_new = w_new - (mean_relax * rate) * (mu_post - drift)
                    p.data[:vocab_rows].copy_(w_new.to(p.dtype))
                    if p.size(0) > vocab_rows:
                        p.data[vocab_rows:].add_((-rate * d[vocab_rows:]).to(p.dtype))
                else:
                    if use_d1:
                        g_v = p.grad[:vocab_rows]
                        rn = torch.linalg.vector_norm(g_v.float(), dim=-1, keepdim=True)
                        tau = snr_k * rn.mean().clamp_min(1e-8)
                        g_v.mul_((rn / (rn + tau)).to(g_v.dtype))
                        mu_pre = p.data[:vocab_rows].float().mean(dim=0, keepdim=True)
                    if p3_optim is not None and p.is_cuda and wd == 0.0 and p.size(0) <= 262144 and p.numel() <= 16385 * 512:
                        p3_optim.balanced_matrix(p, p.grad, mom, beta, rate)
                    else:
                        g = p.grad.float()
                        mom.lerp_(g, 1.0 - beta)
                        look = torch.lerp(g, mom, beta)
                        d = v11_optim.balance_direction(look)
                        if wd:
                            p.add_(v11_optim.cautious_source(p.data.float(), d), alpha=-(rate * wd))
                        p.add_(d, alpha=-rate)
                    if use_d1:
                        w_v = p.data[:vocab_rows].float()
                        mu_post = w_v.mean(dim=0, keepdim=True)
                        drift = mu_post - mu_pre
                        w_v.sub_(drift)
                        if mean_relax > 0.0:
                            w_v.add_(mu_post - drift, alpha=-(mean_relax * rate))
                        p.data[:vocab_rows].copy_(w_v.to(p.dtype))

            elif grp_name == "static_engram" and use_e4:
                wd_hash = e4_wd_t0 if idx == 0 else e4_wd_t1
                w = p.data.float().view(4, -1, p.size(-1))
                g = p.grad.float().view_as(w)
                m_buf = mom.view_as(w)
                rho = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
                hit = rho > 0.0
                active_mean = rho.sum(dim=1, keepdim=True) / hit.sum(dim=1, keepdim=True).clamp_min(1)
                snr = torch.where(hit, rho / (rho + snr_k * active_mean.clamp_min(1e-8)), 0.0)
                g_snr = g * snr
                m_buf.lerp_(g_snr, 1.0 - beta)
                look = torch.lerp(g_snr, m_buf, beta)
                u_bal = v11_optim.balance_direction(look.view(-1, p.size(-1))).view_as(g)
                wd_eff = wd_hash * (1.0 - 0.85 * snr)
                w_new = w * (1.0 - rate * wd_eff) - torch.where(hit, rate * u_bal, 0.0)
                p.data.copy_(w_new.view_as(p).to(p.dtype))

            else:
                if p3_optim is not None and p.is_cuda and wd == 0.0 and p.size(0) <= 262144 and p.numel() <= 16385 * 512:
                    p3_optim.balanced_matrix(p, p.grad, mom, beta, rate)
                else:
                    g = p.grad.float()
                    mom.lerp_(g, 1.0 - beta)
                    look = torch.lerp(g, mom, beta)
                    d = v11_optim.balance_direction(look)
                    if wd:
                        p.add_(v11_optim.cautious_source(p.data.float(), d), alpha=-(rate * wd))
                    p.add_(d, alpha=-rate)
            state["step"] += 1


# ---------------------------------------------------------------------------
# E3: 4-Bucket Zero-Sync Spike-Only ZClip-4
# ---------------------------------------------------------------------------

class SpikeOnlyDeviceZClip:
    """E3 ZClip-4: zero-host-sync spike-only ceiling min(max(cap, mu + 2*sigma), 1.35*cap)."""

    def __init__(
        self,
        device: torch.device,
        *,
        max_clip: float,
        alpha: float = 0.97,
        z_thresh: float = 2.0,
        eps: float = 1e-6,
    ):
        self.alpha = float(alpha)
        self.z_thresh = float(z_thresh)
        self.max_clip = float(max_clip)
        self.eps = float(eps)
        self.step_count = torch.zeros((), device=device, dtype=torch.int64)
        self.mu = torch.zeros((), device=device, dtype=torch.float32)
        self.m2 = torch.zeros((), device=device, dtype=torch.float32)

    @torch.no_grad()
    def step_clip_(self, params: list[torch.Tensor]) -> torch.Tensor:
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return torch.zeros((), device=self.mu.device, dtype=torch.float32)
        norms = torch._foreach_norm(grads)
        gnorm = torch.linalg.vector_norm(torch.stack([n.float() for n in norms]))
        self.step_count.add_(1)
        active = self.step_count >= 20
        is_first = self.step_count == 1
        sigma = self.m2.clamp_min(1e-12).sqrt()
        thresh = self.mu + self.z_thresh * sigma
        budget = torch.maximum(gnorm.new_full((), self.max_clip), thresh)
        hard = gnorm.new_full((), 1.35 * self.max_clip)
        ceil = torch.where(active, torch.minimum(budget, hard), hard)
        scale = (ceil / gnorm.clamp_min(self.eps)).clamp_max(1.0)
        torch._foreach_mul_(grads, scale)
        winsor = torch.minimum(gnorm, torch.where(active, thresh, gnorm))
        new_mu = torch.where(is_first, winsor, self.alpha * self.mu + (1.0 - self.alpha) * winsor)
        diff = winsor - new_mu
        new_m2 = torch.where(
            is_first,
            torch.zeros_like(winsor),
            self.alpha * self.m2 + (1.0 - self.alpha) * diff * diff,
        )
        self.mu.copy_(new_mu)
        self.m2.copy_(new_m2)
        return gnorm

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "step_count": self.step_count.detach().cpu().clone(),
            "mu": self.mu.detach().cpu().clone(),
            "m2": self.m2.detach().cpu().clone(),
        }

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.step_count.copy_(state["step_count"].to(device=self.step_count.device, dtype=self.step_count.dtype))
        self.mu.copy_(state["mu"].to(device=self.mu.device, dtype=self.mu.dtype))
        self.m2.copy_(state["m2"].to(device=self.m2.device, dtype=self.m2.dtype))


def partition_d4_params_v30(model, opt) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Disjoint D4 route/trunk partition including Wave 14 `w14_wd01` in route."""
    route_groups = {"matrix", "control", "control_vec", "canon", "bridge", "w11_wd01", "w14_wd01"}
    route_ids = {id(p) for g in opt.adamw.param_groups if g.get("group") in route_groups for p in g["params"]}
    route_ps = [p for p in model.parameters() if id(p) in route_ids]
    trunk_ps = [p for p in model.parameters() if id(p) not in route_ids]
    return route_ps, trunk_ps


def partition_zclip4_params(model, opt) -> dict[str, list[torch.Tensor]]:
    """E3 ZClip-4 disjoint partition of all non-Muon parameters into 4 buckets."""
    muon_ids = {id(p) for g in opt.muon.param_groups for p in g["params"]}
    group_of = {id(p): g["group"] for g in opt.param_groups for p in g["params"]}
    buckets: dict[str, list[torch.Tensor]] = {
        "vocab": [],
        "trunk_adam": [],
        "ptr_vec": [],
        "hc_route": [],
    }
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in muon_ids:
            continue
        grp = group_of[pid]
        if name == "emb.weight":
            buckets["vocab"].append(p)
        elif grp in ("canon", "control_vec") or name.startswith("pointer."):
            buckets["ptr_vec"].append(p)
        elif grp in ("nodecay", "values", "keys", "static_engram"):
            buckets["trunk_adam"].append(p)
        else:
            buckets["hc_route"].append(p)
    return buckets


# ---------------------------------------------------------------------------
# E5: Soft mHC2 0.50 Ceiling Guard & Scale-Safe 3% [128, 4096] Tri-SWA
# ---------------------------------------------------------------------------

@torch.no_grad()
def e5_anchor_hc_projs_(model, ctrl_lr: float, *, ceiling: float = 0.50, coeff: float = 0.005) -> None:
    """E5 StreamBalance: gentle soft ceiling on mHC2 projection row norms above 0.50."""
    if ctrl_lr <= 0.0:
        return
    alpha_hc = coeff * ctrl_lr
    for blk in model.layers:
        for k in (0, 1):
            p = blk.hc[k].proj.weight
            rn = torch.linalg.vector_norm(p.data.float(), dim=-1, keepdim=True)
            shrink = (1.0 - ceiling / rn.clamp_min(1e-8)).clamp_min(0.0)
            p.data.sub_((alpha_hc * p.data.float() * shrink).to(p.dtype))


class StreamingTriSWA:
    """Memory-bounded exact streaming CPU Tri-SWA with resume support.

    Supports both D3 HorizonCappedTriangularCPUSWA (frac=0.015, max=128) and
    E5 ScaleSafeTriSWA (frac=0.03, clamped to [128, 4096]).
    """

    def __init__(
        self,
        steps: int,
        *,
        scale_safe: bool = False,
        max_snaps: int = 16,
    ):
        self.steps = int(steps)
        self.scale_safe = bool(scale_safe)
        if scale_safe:
            win = min(self.steps, max(128, min(4096, round(0.03 * self.steps))))
        else:
            win = max(16, min(128, round(0.015 * self.steps)))
            win = min(self.steps, win)
        self.start = max(1, self.steps - win)
        self.stride = max(1, round(win / max(1, max_snaps)))
        self.times = tuple(
            t for t in range(self.start, self.steps + 1) if (t - self.start) % self.stride == 0 or t == self.steps
        )
        self.weights: dict[str, list[float]] = {}
        for tag, power in (("tri_linear", 1.0), ("tri_quad", 2.0)):
            vals = [float(k) ** power for k in range(1, len(self.times) + 1)]
            wsum = sum(vals)
            self.weights[tag] = [v / wsum for v in vals]
        self.averages: dict[str, dict[str, torch.Tensor]] = {"tri_linear": {}, "tri_quad": {}}
        self.recorded = 0

    @torch.no_grad()
    def maybe_record(self, model, step_1based: int) -> bool:
        if step_1based not in self.times:
            return False
        if self.recorded >= len(self.times) or step_1based != self.times[self.recorded]:
            raise RuntimeError(f"SWA snapshot out of order: step={step_1based}, expected={self.times[self.recorded]}")
        for key, value in model.state_dict().items():
            cpu = value.detach().to(device="cpu", dtype=torch.float32)
            for tag, avg in self.averages.items():
                if key not in avg:
                    avg[key] = torch.zeros_like(cpu)
                avg[key].add_(cpu, alpha=self.weights[tag][self.recorded])
        self.recorded += 1
        return True

    @torch.no_grad()
    def evaluate_and_gate(self, model, raw_mix_bpb: float, probe_fn) -> dict:
        if self.recorded < 2:
            return dict(
                accepted=False,
                candidate="raw",
                snapshots=self.recorded,
                snapshot_steps=list(self.times),
                scale_safe=self.scale_safe,
                raw_bpb=raw_mix_bpb,
                swa_bpb=raw_mix_bpb,
                candidates={},
            )
        dev = next(model.parameters()).device
        raw_sd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        best_name, best_bpb = "raw", float(raw_mix_bpb)
        cand_scores: dict[str, float] = {}
        try:
            for tag in ("tri_linear", "tri_quad"):
                cand_sd = {k: self.averages[tag][k].to(device=dev, dtype=raw_sd[k].dtype) for k in raw_sd}
                model.load_state_dict(cand_sd, strict=True)
                bpb = float(probe_fn())
                cand_scores[tag] = round(bpb, 6)
                if math.isfinite(bpb) and bpb < best_bpb:
                    best_name, best_bpb = tag, bpb
        finally:
            if best_name == "raw":
                model.load_state_dict({k: v.to(device=dev) for k, v in raw_sd.items()}, strict=True)
            else:
                model.load_state_dict(
                    {k: self.averages[best_name][k].to(device=dev, dtype=raw_sd[k].dtype) for k in raw_sd},
                    strict=True,
                )
        return dict(
            accepted=(best_name != "raw"),
            candidate=best_name,
            snapshots=self.recorded,
            snapshot_steps=list(self.times),
            scale_safe=self.scale_safe,
            raw_bpb=float(raw_mix_bpb),
            swa_bpb=float(best_bpb),
            candidates=cand_scores,
        )

    def state_dict(self) -> dict:
        return dict(
            steps=self.steps,
            scale_safe=self.scale_safe,
            times=list(self.times),
            recorded=self.recorded,
            averages={tag: {k: v.clone() for k, v in sd.items()} for tag, sd in self.averages.items()},
        )

    def load_state_dict(self, state: dict) -> None:
        if (
            int(state["steps"]) != self.steps
            or bool(state["scale_safe"]) != self.scale_safe
            or tuple(state["times"]) != self.times
        ):
            raise ValueError("TriSWA checkpoint metadata mismatch")
        self.recorded = int(state["recorded"])
        self.averages = {tag: {k: v.clone() for k, v in sd.items()} for tag, sd in state["averages"].items()}


# ---------------------------------------------------------------------------
# Unified Wave 14 Optimizer Builder
# ---------------------------------------------------------------------------

def build_v30_optimizer(
    model,
    dev=None,
    *,
    peak: float = v11_optim.MUON_PEAK,
) -> v26_optim.V26HybridOptimizer:
    """Build Kora v3.0 optimizer with strict Wave 14 anti-blowup ownership and E3/E5 splits."""
    if dev is None:
        dev = model.emb.weight.device
    v30 = getattr(model, "v30_flags", frozenset())
    v26 = getattr(model, "v26_flags", frozenset(("j3",)))
    v27 = getattr(model, "v27_flags", frozenset(("j3", "d1", "d2", "d3", "d4")))

    groups: dict[str, list[torch.Tensor]] = {
        "matrix": [],
        "nodecay": [],
        "w14_wd01": [],
        "values": [],
        "keys": [],
    }
    for name, p in model.named_parameters():
        w14_b = w14_param_bucket(v30, name)
        if w14_b is not None:
            key = w14_b
        elif name.startswith("memory.tables.") or name.endswith(".values.weight"):
            key = "values"
        elif name.endswith((".k1", ".k2", ".u", ".u2")):
            key = "keys"
        elif (
            p.ndim <= 1
            or name == "emb.weight"
            or name in ("pointer.qn_w", "pointer.kn_w")
            or name.endswith(".read_w")
        ):
            key = "nodecay"
        else:
            key = "matrix"
        groups[key].append(p)

    spec = (
        ("matrix", 1.0, 0.03),
        ("nodecay", 1.0, 0.0),
        ("w14_wd01", 1.0, 0.015),
        ("values", 5.0, 0.0),
        ("keys", 2.0, 0.0),
    )
    adam = [
        dict(group=k, params=groups[k], lr=v11_optim.ADAM_PEAK * mult, mult=mult, weight_decay=wd)
        for k, mult, wd in spec
        if groups[k]
    ]

    # NorMuon partition (all base 2D/3D hidden weights; zero new V2-V5 tensors!)
    hidden: dict[tuple, list[torch.Tensor]] = {}
    identities: set[int] = set()
    for name, p in model.named_parameters():
        if is_w14_new_param(v30, name):
            continue
        if v11_optim.STACKED.fullmatch(name) or v26_optim.V26_TRIMEM_HIDDEN.fullmatch(name):
            layout = tuple(v26_optim._logical_shapes_v26(model, name, p, v26))
            split = layout if p.ndim == 2 and (len(layout) != 1 or layout[0][0] != 1) else ()
            for sh in layout:
                if min(sh[-2], sh[-1]) % 32 != 0:
                    raise RuntimeError(f"NorMuon tensor {name} slice {sh} violates r % 32 == 0")
            hidden.setdefault((tuple(p.shape), split), []).append(p)
            identities.add(id(p))

    v25_optim._move_params(adam, identities)
    muon = []
    for (shape, split), params in sorted(hidden.items()):
        mult = v11_optim.muon_multiplier(*shape[-2:], peak=peak)
        muon.append(
            dict(
                group="muon",
                shape=shape,
                split=split,
                params=params,
                lr=v11_optim.ADAM_PEAK * mult,
                mult=mult,
                weight_decay=0.03,
                momentum=v11_optim.MUON_MOMENTUM,
                normuon=model.normuon,
                cwd=model.cwd,
            )
        )

    named = dict(model.named_parameters())

    def add_group(group_name: str, params: list[torch.Tensor], mult: float, wd: float):
        if not params:
            return
        ids = {id(p) for p in params}
        v25_optim._move_params(adam, ids)
        adam.append(
            dict(
                group=group_name,
                params=params,
                lr=v11_optim.ADAM_PEAK * mult,
                mult=mult,
                weight_decay=wd,
            )
        )

    canon_ps = [p for n, p in named.items() if ".canon." in n and n.endswith(".weight")]
    add_group("canon", canon_ps, mult=10.0, wd=0.0)

    # Control plane: exclude ALL Wave 14 new tensors (zero new V2-V5 tensors in 8x control!)
    ctrl_names = [n for n in named if v26_optim._is_v26_control(n, v26) and not is_w14_new_param(v30, n)]
    add_group("control", [named[n] for n in ctrl_names], mult=8.0, wd=0.0)

    # Sinkhorn groups: emb.weight + memory.tables.{0,1}.weight
    tied = [model.emb.weight]
    tables = [table.weight for table in model.memory.tables]
    v25_optim._move_params(adam, {id(p) for p in tied + tables})
    adam = [g for g in adam if g["params"]]

    balanced = [
        dict(
            group="tied_vocab",
            params=tied,
            mult=1.0,
            lr=v11_optim.ADAM_PEAK * 1.0,
            weight_decay=0.0,
            gamma=v11_optim.SINK_GAMMA,
            momentum=0.95,
            subtable_sparse=False,
        ),
        dict(
            group="static_engram",
            params=tables,
            mult=5.0,
            lr=v11_optim.ADAM_PEAK * 5.0,
            weight_decay=0.0,
            gamma=v11_optim.SINK_GAMMA,
            momentum=0.95,
            beta_lazy=0.99,
            subtable_sparse=False,
            n_sub=4,
        ),
    ]

    opt = v26_optim.V26HybridOptimizer(adam, muon, dev, balanced, subtable_sparse=False)

    # D2 control partition (active on V27_Base and all v3.0 arms)
    if "d2" in v27:
        opt._d2_id_logits, opt._d2_sem_biases = v27_optim._apply_d2_control_partition(opt, named)
    else:
        opt._d2_id_logits, opt._d2_sem_biases = [], []

    # E3 HeadMuon: (2, 32, 512) per-head NorMuon on pointer.v ONLY (bank.values stays V27 AdamW)
    if "e3" in v30:
        pv = model.pointer.v.weight
        split_2x32 = ((2, 32, model.c.d),)
        if min(split_2x32[0][-2], split_2x32[0][-1]) % 32 != 0:
            raise RuntimeError(f"E3 pointer.v split violates r % 32 == 0: {split_2x32}")
        new_muon = []
        pv_group = None
        for g in opt.muon.param_groups:
            ps = g["params"]
            if any(p is pv for p in ps):
                rest = [p for p in ps if p is not pv]
                if rest:
                    new_muon.append({**g, "params": rest})
                mult = v11_optim.muon_multiplier(32, model.c.d, peak=peak)
                pv_group = {
                    **g,
                    "shape": tuple(pv.shape),
                    "split": split_2x32,
                    "params": [pv],
                    "mult": mult,
                    "lr": v11_optim.ADAM_PEAK * mult,
                    "weight_decay": 0.01,
                }
            else:
                new_muon.append(g)
        if pv_group is None:
            raise RuntimeError("E3 failed to locate pointer.v.weight in NorMuon groups")
        new_muon.append(pv_group)
        opt.muon.param_groups = new_muon

    # E5 HeadKV-Muon: optimizer-only K/V (2x(256, 512)) & Q (8x(64, 512)) polar5 split
    if "e5" in v30:
        q_ids = {id(blk.q.weight) for blk in model.layers}
        kv_ids = {id(blk.kv.weight) for blk in model.layers}
        q_split = ((model.c.heads, model.c.head, model.c.d),)
        kv_split = ((2, model.c.kv * model.c.head, model.c.d),)
        for sh in (*q_split, *kv_split):
            if min(sh[-2], sh[-1]) % 32 != 0:
                raise RuntimeError(f"E5 Q/KV split violates r % 32 == 0: {sh}")
        new_muon = []
        q_ps, kv_ps = [], []
        q_tpl = kv_tpl = None
        for g in opt.muon.param_groups:
            rest = []
            for p in g["params"]:
                if id(p) in q_ids:
                    q_ps.append(p)
                    q_tpl = g
                elif id(p) in kv_ids:
                    kv_ps.append(p)
                    kv_tpl = g
                else:
                    rest.append(p)
            if rest:
                new_muon.append({**g, "params": rest})
        if q_ps and q_tpl is not None:
            new_muon.append({**q_tpl, "split": q_split, "params": q_ps})
        if kv_ps and kv_tpl is not None:
            new_muon.append({**kv_tpl, "split": kv_split, "params": kv_ps})
        opt.muon.param_groups = new_muon

    opt.refresh()

    # Strict invariants verification
    owned = [id(p) for g in opt.param_groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    if len(owned) != len(set(owned)) or set(owned) != set(expected):
        raise RuntimeError(
            f"Kora v3.0 optimizer ownership bijection failed: owned={len(owned)} unique={len(set(owned))} model={len(expected)}"
        )

    id_to_name = {id(p): n for n, p in named.items()}
    for g in opt.param_groups:
        gname = g.get("group")
        if gname in ("control", "control_vec", "muon", "tied_vocab", "static_engram"):
            for p in g["params"]:
                nm = id_to_name[id(p)]
                if is_w14_new_param(v30, nm):
                    raise RuntimeError(f"Wave 14 param {nm} illegally routed to {gname}")
    for g in opt.adamw.param_groups:
        if tuple(g["betas"]) != (0.9, 0.95):
            raise RuntimeError(f"Unexpected AdamW betas in {g['group']}: {g['betas']}")
    for g in opt.muon.param_groups:
        for p in g["params"]:
            phys = tuple(p.shape[-2:])
            split = g.get("split") or ((p.numel() // (phys[0] * phys[1]), *phys),)
            total = 0
            for copies, m, n in split:
                r, s = sorted((m, n))
                if r % 32 != 0 or (m * n) % 4 != 0 or n != p.shape[-1] or s > 2304:
                    raise RuntimeError(f"NorMuon ABI violation on {id_to_name[id(p)]}: split={split}")
                total += copies * m * n
            if total != p.numel():
                raise RuntimeError(f"Incomplete NorMuon decomposition on {id_to_name[id(p)]}: {total} != {p.numel()}")
    return opt
