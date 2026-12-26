"""Kora J3 + D1..D4 and Kora v3.0 E2..E5 dynamics on a constant-token WSD schedule."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass

import torch

import _optim_math as ref
import blackwell_triton_ops as ops
from config_510m import GLOBAL_TOKENS
from sigreg_510m import E2_LAM_MAX, E2_RAMP_END, E2_START_FRAC

ZCLIP4_CAPS = (
    ("vocab", 0.85),
    ("trunk_adam", 0.65),
    ("ptr_vec", 0.90),
    ("hc_route", 0.55),
)


def swa_window_size(steps, *, scale_safe=False):
    if scale_safe:
        return min(steps, max(128, min(4096, round(steps * 0.03))))
    return min(steps, max(1, min(128, max(16, round(steps * 0.015)))))


@dataclass(frozen=True)
class Schedule:
    steps: int
    batch_tokens: int = GLOBAL_TOKENS
    floor: float = 0.020
    warmup: float = 0.03
    decay: float = 0.15
    v30_dynamics: bool = True

    def __post_init__(self):
        if self.steps < 1 or self.batch_tokens < 1 or not 0 < self.floor <= 1:
            raise ValueError("Invalid training horizon or WSD floor")
        if not 0 < self.warmup < 1-self.decay < 1:
            raise ValueError("Invalid WSD boundaries")

    @property
    def warm_steps(self):
        return min(self.steps, max(1, round(self.steps*self.warmup)))

    @property
    def stable_end(self):
        return max(self.warm_steps, min(self.steps-1, round(self.steps*(1-self.decay))))

    @property
    def bias_base(self):
        # Lower long-horizon 30B/45B load-bias step rate while keeping short runs responsive.
        total_tokens = self.steps * self.batch_tokens
        return min(0.025, max(0.003, 0.025 * math.sqrt(1_000_000_000. / max(1_000_000_000., total_tokens))))

    @property
    def bias_freeze_start(self):
        start = self.stable_end
        decay_steps = self.steps - start
        swa_window = swa_window_size(self.steps, scale_safe=self.v30_dynamics)
        if decay_steps > swa_window:
            tail = max(swa_window, round(0.03 * decay_steps))
            return max(start + 1, self.steps - tail + 1)
        return self.steps + 1

    def at(self, step):
        if not 1 <= step <= self.steps:
            raise ValueError("Optimizer step outside schedule")
        # No cosine before the WSD boundary and no restart at context changes.
        warm, start = self.warm_steps, self.stable_end
        u = max(0., (step-start)/max(1, self.steps-start))
        remaining = 0.5*(1 + math.cos(math.pi*u))
        if step <= warm:
            phase, factor = "warmup", step/warm
        elif step <= start:
            phase, factor = "stable", 1.
        else:
            phase, factor = "decay", self.floor + (1-self.floor)*remaining
        # Sync D2 control taper to WSD Stage B (completes at stable_end, not hardcoded 4B).
        taper_start = max(warm, round(0.15 * start))
        taper_end = start if start > taper_start else self.steps
        progress = (step - taper_start) / max(1, taper_end - taper_start)
        taper = 0.5*(1-math.cos(math.pi*max(0., min(1., progress))))
        # Never decay load-balancing bias rate during warmup (prevents early router collapse).
        # Decay smoothly across WSD Stage C and freeze over the Tri-SWA tail window.
        base_rate = self.bias_base
        if step <= start:
            bias_rate = base_rate
        else:
            freeze_at = self.bias_freeze_start
            if freeze_at <= self.steps:
                if step >= freeze_at:
                    bias_rate = 0.
                else:
                    v = (step - start) / max(1, freeze_at - start)
                    bias_rate = base_rate * 0.5 * (1 + math.cos(math.pi * v))
            else:
                bias_rate = base_rate * remaining
        # E2 AdaSemReg piecewise schedule: 5% delay, 5%->15% sin^2 ramp, flat plateau,
        # smooth cosine tail anneal synchronized with WSD Stage C decay (remaining).
        if self.v30_dynamics:
            p = step / self.steps
            if p < E2_START_FRAC:
                e2_lam = 0.0
            elif p < E2_RAMP_END:
                u_r = (p - E2_START_FRAC) / max(1e-6, E2_RAMP_END - E2_START_FRAC)
                e2_lam = E2_LAM_MAX * (math.sin(0.5 * math.pi * u_r) ** 2) * remaining
            else:
                e2_lam = E2_LAM_MAX * remaining
        else:
            e2_lam = 0.0
        return Rates(step, phase, factor, taper, remaining, bias_rate, e2_lam)


@dataclass(frozen=True)
class Rates:
    step: int
    phase: str
    factor: float
    taper: float
    remaining: float
    bias_rate: float = 0.025
    e2_lambda: float = 0.0

    def multiplier(self, name, start):
        if name in ("control", "control_vec", "canon"):
            end = 2.5 if name == "canon" else 1.5
            return start + self.taper*(end-start)
        return start

    def apply_regularizers(self, model):
        model.memory.drop_buf.fill_(model.c.dropout*self.remaining)
        model.pointer.drop_buf.fill_(model.c.pointer_dropout*self.remaining)
        model.anchor_buf.fill_(0.01 + (model.c.base_anchor-0.01)*self.remaining)
        model.sigreg_scale.fill_(self.remaining)
        if hasattr(model, "e2_lambda"):
            model.e2_lambda.fill_(self.e2_lambda)


class BalancedNesterov(torch.optim.Optimizer):
    """D1 soft SNR + BOS-safe centering on tied_vocab; optional E4 HashGuard on static_engram."""

    def __init__(self, groups, *, triton=False, hash_guard=False, bos_safe=False):
        super().__init__(groups, dict(momentum=0.95, gamma=ref.SINK_GAMMA,
                                     weight_decay=0., rho=0.25, mean_relax=0.10,
                                     e4_wd_t0=0.004, e4_wd_t1=0.015))
        self.triton = triton
        self.hash_guard = hash_guard
        self.bos_safe = bos_safe

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta = group["momentum"]
            rate = group["lr"]*group["gamma"]
            grp_name = group["group"]
            center = grp_name == "tied_vocab"
            use_e4 = self.hash_guard and grp_name == "static_engram"
            for idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state.update(momentum_buffer=torch.zeros_like(p, dtype=torch.float32), step=0)
                mom = state["momentum_buffer"]
                grad = p.grad.float()
                if use_e4:
                    wd_hash = group["e4_wd_t0"] if idx == 0 else group["e4_wd_t1"]
                    w = p.float().view(4, -1, p.size(-1))
                    g = grad.view_as(w)
                    m_buf = mom.view_as(w)
                    rho = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
                    hit = rho > 0.0
                    active_mean = rho.sum(dim=1, keepdim=True) / hit.sum(dim=1, keepdim=True).clamp_min(1)
                    snr = torch.where(hit, rho / (rho + group["rho"] * active_mean.clamp_min(1e-8)), 0.0)
                    g_snr = g * snr
                    m_buf.lerp_(g_snr, 1.0 - beta)
                    look = torch.lerp(g_snr, m_buf, beta)
                    look_2d = look.reshape(-1, p.size(-1))
                    if self.triton and p.is_cuda:
                        u_bal = ops.sinkhorn_triton_direction(look_2d).view_as(g)
                    else:
                        u_bal = ref.balance_direction(look_2d).view_as(g)
                    wd_eff = wd_hash * (1.0 - 0.85 * snr)
                    w_new = w * (1.0 - rate * wd_eff) - torch.where(hit, rate * u_bal, 0.0)
                    p.copy_(w_new.view_as(p).to(p.dtype))
                else:
                    if center:
                        if self.bos_safe and p.size(0) > 1:
                            g_v = grad[1:]
                            rn = torch.linalg.vector_norm(g_v, dim=-1, keepdim=True)
                            tau = group["rho"]*rn.mean().clamp_min(1e-8)
                            grad = torch.cat((grad[:1], g_v*(rn/(rn+tau))), dim=0)
                            previous_mean = p[1:].float().mean(0, keepdim=True)
                        else:
                            rn = torch.linalg.vector_norm(grad, dim=-1, keepdim=True)
                            tau = group["rho"]*rn.mean().clamp_min(1e-8)
                            grad = grad*(rn/(rn+tau))
                            previous_mean = p.float().mean(0, keepdim=True)
                    if self.triton and p.is_cuda:
                        updated, next_mom = ops.sinkhorn_triton_step(
                            p, grad, mom, rate, beta, 0., False, 0.)
                        p.copy_(updated)
                        mom.copy_(next_mom)
                    else:
                        mom.lerp_(grad, 1-beta)
                        look = torch.lerp(grad, mom, beta)
                        p.add_(ref.balance_direction(look), alpha=-rate)
                    if center:
                        if self.bos_safe and p.size(0) > 1:
                            w_v = p[1:].float()
                            w_v.sub_(w_v.mean(0, keepdim=True)-previous_mean)
                            w_v.add_(previous_mean, alpha=-group["mean_relax"]*rate)
                            p[1:].copy_(w_v.to(p.dtype))
                        else:
                            p.sub_(p.mean(0, keepdim=True)-previous_mean)
                            p.add_(previous_mean, alpha=-group["mean_relax"]*rate)
                state["step"] += 1


class DisjointZClip:
    """One device-resident, winsorized norm distribution per disjoint parameter set."""

    def __init__(self, params, cap, device):
        self.params, self.cap = tuple(params), cap
        self.mu = torch.zeros((), device=device)
        self.m2 = torch.zeros((), device=device)
        self.steps = torch.zeros((), dtype=torch.int64, device=device)
        self.fires = torch.zeros_like(self.steps)

    def norm(self):
        gradients = [p.grad for p in self.params if p.grad is not None]
        if not gradients:
            return self.mu.new_zeros(())
        return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)).float())

    @torch.no_grad()
    def apply(self, norm):
        gradients = [p.grad for p in self.params if p.grad is not None]
        if not gradients:
            return
        self.steps.add_(1)
        active = self.steps >= 20
        upper = self.mu + 2.5*self.m2.clamp_min(1e-12).sqrt()
        limit = torch.where(active & (norm > upper), upper.clamp_max(self.cap), self.cap)
        scale = (limit/norm.clamp_min(1e-6)).clamp_max(1.)
        self.fires.add_((scale < 1.).long())
        torch._foreach_mul_(gradients, scale)
        sample = torch.where(active, norm.minimum(upper), norm)
        self.mu.copy_(torch.where(self.steps == 1, sample, 0.97*self.mu + 0.03*sample))
        self.m2.mul_(0.97).add_(0.03*(sample-self.mu).square())

    def state_dict(self):
        return {key: getattr(self, key) for key in ("mu", "m2", "steps", "fires")}

    def load_state_dict(self, state):
        if set(state) != set(self.state_dict()):
            raise ValueError("ZClip state layout changed")
        for key, tensor in state.items():
            getattr(self, key).copy_(tensor)


class SpikeOnlyZClip:
    """E3 ZClip-4: zero-host-sync spike-only ceiling min(max(cap, mu + 2*sigma), 1.35*cap)."""

    def __init__(self, params, cap, device, *, alpha=0.97, z_thresh=2.0, eps=1e-6):
        self.params = tuple(params)
        self.cap = float(cap)
        self.alpha = float(alpha)
        self.z_thresh = float(z_thresh)
        self.eps = float(eps)
        self.mu = torch.zeros((), device=device, dtype=torch.float32)
        self.m2 = torch.zeros((), device=device, dtype=torch.float32)
        self.steps = torch.zeros((), dtype=torch.int64, device=device)
        self.fires = torch.zeros_like(self.steps)

    def norm(self):
        gradients = [p.grad for p in self.params if p.grad is not None]
        if not gradients:
            return self.mu.new_zeros(())
        return torch.linalg.vector_norm(torch.stack([n.float() for n in torch._foreach_norm(gradients)]))

    @torch.no_grad()
    def apply(self, norm):
        gradients = [p.grad for p in self.params if p.grad is not None]
        if not gradients:
            return
        self.steps.add_(1)
        active = self.steps >= 20
        is_first = self.steps == 1
        sigma = self.m2.clamp_min(1e-12).sqrt()
        thresh = self.mu + self.z_thresh * sigma
        budget = torch.maximum(norm.new_full((), self.cap), thresh)
        hard = norm.new_full((), 1.35 * self.cap)
        ceil = torch.where(active, torch.minimum(budget, hard), hard)
        scale = (ceil / norm.clamp_min(self.eps)).clamp_max(1.0)
        self.fires.add_((scale < 1.0).long())
        torch._foreach_mul_(gradients, scale)
        winsor = torch.minimum(norm, torch.where(active, thresh, norm))
        new_mu = torch.where(is_first, winsor, self.alpha * self.mu + (1.0 - self.alpha) * winsor)
        diff = winsor - new_mu
        new_m2 = torch.where(
            is_first,
            torch.zeros_like(winsor),
            self.alpha * self.m2 + (1.0 - self.alpha) * diff * diff,
        )
        self.mu.copy_(new_mu)
        self.m2.copy_(new_m2)

    def state_dict(self):
        return {key: getattr(self, key) for key in ("mu", "m2", "steps", "fires")}

    def load_state_dict(self, state):
        if set(state) != set(self.state_dict()):
            raise ValueError("ZClip4 state layout changed")
        for key, tensor in state.items():
            getattr(self, key).copy_(tensor)


@torch.no_grad()
def e5_anchor_hc_projs_(hc_projs, ctrl_lr, *, ceiling=0.50, coeff=0.005):
    """E5 StreamBalance: gentle soft ceiling on mHC2 projection row norms above 0.50."""
    if ctrl_lr <= 0.0 or not hc_projs:
        return
    alpha_hc = coeff * ctrl_lr
    for p in hc_projs:
        rn = torch.linalg.vector_norm(p.data.float(), dim=-1, keepdim=True)
        shrink = (1.0 - ceiling / rn.clamp_min(1e-8)).clamp_min(0.0)
        p.data.sub_((alpha_hc * p.data.float() * shrink).to(p.dtype))


class TriSWA:
    """Two streaming CPU means over at most 16 observations in the tail window.

    Supports both legacy D3 (1.5%, capped at 128) and E5 scale-safe (3%, clamped to [128, 4096]).
    Integer weights j and j**2 reproduce linear and quadratic triangular candidates
    with constant memory. Raw model, load biases and optimizer remain resumable.
    """

    def __init__(self, steps, fraction=0.015, max_steps=128, max_snaps=16, *, scale_safe=False):
        self.steps = steps
        self.scale_safe = bool(scale_safe)
        if self.scale_safe:
            self.window = swa_window_size(steps, scale_safe=True)
        else:
            self.window = min(steps, max(1, min(max_steps, max(16, round(steps*fraction)))))
        n = min(max_snaps, self.window)
        self.indices = tuple(steps-round((n-1-i)*(self.window-1)/max(1, n-1)) for i in range(n))
        self.count = 0
        self.means = {"tri_linear": {}, "tri_quad": {}}

    @property
    def lags(self):
        return {name: sum((self.steps-s)*j**p for j, s in enumerate(self.indices, 1))
                 / sum(j**p for j in range(1, len(self.indices)+1))
                for p, name in enumerate(self.means, 1)}

    @torch.no_grad()
    def record(self, model, step):
        if step not in self.indices:
            return False
        if self.count >= len(self.indices) or step != self.indices[self.count]:
            raise RuntimeError("Missing or repeated Tri-SWA observation")
        self.count += 1
        j = self.count
        rates = (2/(j+1), 6*j/((j+1)*(2*j+1)))
        for key, value in model.state_dict().items():
            if (not value.is_floating_point() or key.endswith((".ema", ".ema1", ".ema2"))
                    or (model.mtp_only and not key.startswith("mtp."))):
                continue
            sample = value.detach().to(device="cpu", dtype=torch.float32)
            for average, rate in zip(self.means.values(), rates, strict=True):
                if j == 1:
                    average[key] = sample.clone()
                else:
                    average[key].lerp_(sample, rate)
        return True

    @torch.no_grad()
    def evaluate_and_gate(self, model, probe, export=None):
        """Probe candidates on identical data. Restore raw weights even after exceptions."""
        mode = model.training
        model.eval()
        keys = self.means["tri_linear"].keys()
        live = model.state_dict()
        saved = {k: live[k].to("cpu", copy=True) for k in keys}
        scores = {}

        def install(values):
            for key, tensor in values.items():
                live[key].copy_(tensor)
            if getattr(model, "_bf16_shadow", None):
                model.refresh_bf16_shadow()

        try:
            if getattr(model, "_bf16_shadow", None):
                model.refresh_bf16_shadow()
            scores["raw"] = float(probe())
            if not math.isfinite(scores["raw"]):
                raise FloatingPointError("Nonfinite raw model score")
            winner = "raw"
            if self.count >= 2:
                for name, candidate in self.means.items():
                    install(candidate)
                    score = float(probe())
                    scores[name] = score if math.isfinite(score) else None
                    if math.isfinite(score) and score < scores[winner]:
                        winner = name
            if export is not None:
                install(saved if winner == "raw" else self.means[winner])
                export(winner)
            return dict(candidate=winner, accepted=winner != "raw", scores=scores, snapshots=self.count)
        finally:
            install(saved)
            model.train(mode)

    def state_dict(self):
        return dict(indices=self.indices, count=self.count, means=self.means)

    def load_state_dict(self, state, model):
        if (tuple(state["indices"]) != self.indices or not 0 <= state["count"] <= len(self.indices)
                or set(state["means"]) != set(self.means)):
            raise ValueError("Tri-SWA plan mismatch")
        expected = {k: v.shape for k, v in model.state_dict().items()
                    if v.is_floating_point() and not k.endswith((".ema", ".ema1", ".ema2"))
                    and (not model.mtp_only or k.startswith("mtp."))} if state["count"] else {}
        for candidate in state["means"].values():
            if {k: t.shape for k, t in candidate.items()} != expected:
                raise ValueError("Invalid Tri-SWA state")
        self.count = state["count"]
        self.means = {n: {k: t.cpu() for k, t in avg.items()} for n, avg in state["means"].items()}



_MATRICES = re.compile(
    r"(?:(?:layers\.\d+|mtp\.block)\.(?:q|kv|out|up|down)|memory\.out\.\d+"
    r"|semantic\.\d+\.(?:query|out)|pointer\.[qkv]|mtp\.fuse)\.weight"
    r"|layers\.\d+\.experts\.(?:up|down)"
)
_ADAM = dict(matrix=(1., 0.03), scalar=(1., 0.), control_scalar=(1., 0.),
             values=(5., 0.), keys=(2., 0.),
             control=(8., 0.), control_vec=(4., 0.015), canon=(10., 0.))


def logical_layout(c, name, p):
    if p.ndim == 3:
        return (tuple(p.shape),)
    v30 = bool(getattr(c, "v30_dynamics", False))
    if name.startswith(("layers.", "mtp.block.")):
        if name.endswith(".q.weight"):
            return ((c.heads, c.head, c.d),)
        if name.endswith(".kv.weight"):
            if v30:
                return ((2, c.kv*c.head, c.d),)
            return ((c.kv, c.head, c.d), (1, c.kv*c.head, c.d))
    if name.startswith("semantic.") and name.endswith(".query.weight"):
        return ((2*c.sem_heads, c.sem_key, c.d),)
    if v30 and name == "pointer.v.weight":
        return ((2, 32, c.d),)
    return ((1, *p.shape),)


def adam_group(name, p):
    if ".canon." in name:
        return "canon"
    if name == "bank.values.weight":
        return "values"
    if name in ("bank.k1", "bank.k2", "bank.u"):
        return "keys"
    if (name.startswith("depth.")
            or (name.startswith("semantic.") and name.endswith((".gate.weight", ".gate.bias", ".log_tau")))
            or name.startswith("pointer.witness.")
            or name in ("pointer.gate.weight", "pointer.gate.bias", "pointer.confidence",
                        "pointer.log_scale", "pointer.beta1", "pointer.beta2")):
        return "control_vec" if name.endswith((".gate.weight", ".query")) and p.numel() >= 64 else "control"
    if (name in ("pointer.head_ctrl.bias", "pointer.w_sharp", "pointer.u_cmp",
                 "pointer.self_bias_1", "backout_lam", "backout_beta")
            or (name.startswith("memory.gates.") and name.endswith(".bias"))):
        return "control_scalar"
    return "scalar" if p.ndim <= 1 or name in ("pointer.qn_w", "pointer.kn_w") else "matrix"


def partition(model):
    """Single source of truth for optimizer ownership and memory accounting."""
    groups = defaultdict(list)
    muon = defaultdict(list)
    v30 = bool(getattr(model.c, "v30_dynamics", False))
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "emb.weight":
            groups["tied_vocab"].append(p)
        elif name.startswith("memory.tables."):
            groups["static_engram"].append(p)
        elif _MATRICES.fullmatch(name):
            layout = logical_layout(model.c, name, p)
            if any(min(r, s) < 32 or min(r, s) % 32 for _, r, s in layout):
                raise ValueError(f"Unaligned NorMuon matrix {name} {layout}")
            split = layout if p.ndim == 2 and (len(layout) > 1 or layout[0][0] != 1) else ()
            is_e3_pv = v30 and name == "pointer.v.weight"
            wd = 0.01 if is_e3_pv else 0.03
            mult = ref.muon_multiplier(32, model.c.d) if is_e3_pv else ref.muon_multiplier(*p.shape[-2:])
            muon[tuple(p.shape), split, wd, mult].append(p)
        else:
            groups[adam_group(name, p)].append(p)
    sink = []
    for group, mult in (("tied_vocab", 1.), ("static_engram", 5.)):
        if group in groups:
            sink.append(dict(group=group, params=groups.pop(group), mult=mult, lr=ref.ADAM_PEAK*mult))
    adam = []
    for name, params in sorted(groups.items()):
        mult, decay = _ADAM[name]
        adam.append(dict(group=name, params=params, mult=mult, lr=ref.ADAM_PEAK*mult, weight_decay=decay))
    matrices = []
    for (shape, split, wd, mult), params in sorted(muon.items()):
        matrices.append(dict(group="muon", params=params, shape=shape, split=split, mult=mult,
                             lr=ref.ADAM_PEAK*mult, momentum=0.95, weight_decay=wd,
                             normuon=True, cwd=True))
    return dict(muon=matrices, sinkhorn=sink, adamw=adam)


def optimizer_census(model, groups=None):
    groups = partition(model) if groups is None else groups
    names = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    seen, report, rows, polar_flops = [], {}, 0, 0
    for part, spec in groups.items():
        params = [p for g in spec for p in g["params"]]
        seen.extend(id(p) for p in params)
        report[part] = dict(tensors=len(params), parameters=sum(p.numel() for p in params))
        if part == "muon":
            for p in params:
                rows += p.numel()//p.size(-1)
                for copies, h, w in logical_layout(model.c, names[id(p)], p):
                    r, s = sorted((h, w))
                    polar_flops += copies*5*(4*r*r*s + 2*r**3)
    if len(seen) != len(set(seen)) or set(seen) != set(names):
        raise ValueError("Optimizer parameter bijection failed")
    trainable = sum(x["parameters"] for x in report.values())
    state = 4*(trainable + report["adamw"]["parameters"] + rows)
    return dict(parts=report, tensors=len(seen), trainable=trainable, bijective=True,
                optimizer_matrix_bytes=state, normuon_row_elements=rows,
                polar_flops_per_step=polar_flops)


class Optim510M:
    """Full optimizer transaction. Optimizer and routing commits stay outside CUDA Graphs."""

    def __init__(self, model, schedule, *, consolidated=None):
        if bool(model.c.v30_dynamics) != bool(schedule.v30_dynamics):
            raise ValueError("Model and schedule v30_dynamics settings disagree")
        self.model, self.schedule = model, schedule
        self.v30_dynamics = bool(model.c.v30_dynamics)
        self.device = model.emb.weight.device
        groups = partition(model)
        self.census = optimizer_census(model, groups)
        fast = model.c.blackwell_triton and self.device.type == "cuda"
        if consolidated is None:
            consolidated = fast
        self.parts = {}
        if groups["muon"]:
            self.parts["muon"] = (ops.ConsolidatedNorMuon(groups["muon"], compile_kernels=fast)
                                  if consolidated else ref.ReferenceNorMuon(groups["muon"]))
        if groups["sinkhorn"]:
            self.parts["sinkhorn"] = BalancedNesterov(
                groups["sinkhorn"],
                triton=fast,
                hash_guard=self.v30_dynamics,
                bos_safe=self.v30_dynamics,
            )
        self.parts["adamw"] = torch.optim.AdamW(groups["adamw"], betas=(0.9, 0.95),
                                                fused=self.device.type == "cuda")
        self.swa = TriSWA(schedule.steps, scale_safe=self.v30_dynamics)
        self.completed = 0
        self._refresh()
        if self.v30_dynamics:
            self.clippers = {name: SpikeOnlyZClip(self.clip_groups[name], cap, self.device)
                             for name, cap in ZCLIP4_CAPS}
        else:
            self.clippers = {name: DisjointZClip(self.clip_groups[name], cap, self.device)
                             for name, cap in (("trunk", 0.85), ("control", 0.55), ("canon", 0.55))}

    def _refresh(self):
        names = {id(p): n for n, p in self.model.named_parameters()}
        self.param_groups = [g for opt in self.parts.values() for g in opt.param_groups]
        self.layout = [(g["group"], [names[id(p)] for p in g["params"]]) for g in self.param_groups]
        self.muon_params = (tuple(p for g in self.parts["muon"].param_groups for p in g["params"])
                            if "muon" in self.parts else ())
        if self.v30_dynamics:
            muon_ids = {id(p) for p in self.muon_params}
            group_of = {id(p): g["group"] for g in self.param_groups for p in g["params"]}
            self.clip_groups = {"vocab": [], "trunk_adam": [], "ptr_vec": [], "hc_route": []}
            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                pid = id(p)
                if pid in muon_ids:
                    continue
                grp = group_of[pid]
                if name == "emb.weight":
                    self.clip_groups["vocab"].append(p)
                elif grp in ("canon", "control_vec") or name.startswith("pointer."):
                    self.clip_groups["ptr_vec"].append(p)
                elif grp in ("scalar", "values", "keys", "static_engram"):
                    self.clip_groups["trunk_adam"].append(p)
                else:
                    self.clip_groups["hc_route"].append(p)
        else:
            self.clip_groups = {"trunk": [], "control": [], "canon": []}
            for g in self.param_groups:
                name = g["group"]
                bucket = ("canon" if name == "canon" else
                          "control" if name in ("matrix", "control", "control_vec", "control_scalar") else "trunk")
                self.clip_groups[bucket].extend(g["params"])
        self.id_logits = [m.identity_logit for m in self.model.depth.values() if m.identity_logit.requires_grad]
        self.sem_biases = [m.gate.bias for m in self.model.semantic.values() if m.gate.bias.requires_grad]
        self.hc_projs = [blk.hc[k].proj.weight for blk in self.model.layers for k in (0, 1)
                         if blk.hc[k].proj.weight.requires_grad]

    def zero_grad(self, set_to_none=True):
        for opt in self.parts.values():
            opt.zero_grad(set_to_none=set_to_none)

    def prepare(self, step):
        if step != self.completed+1:
            raise ValueError("Nonsequential optimizer update")
        rates = self.schedule.at(step)
        rates.apply_regularizers(self.model)
        for group in self.param_groups:
            group["lr"] = ref.ADAM_PEAK*rates.factor*rates.multiplier(group["group"], group["mult"])
        return rates

    @torch.no_grad()
    def step(self, rates, loss, moe_counts, sem_counts, sem_gates=None):
        if rates.step != self.completed+1:
            raise ValueError("Unexpected optimizer step")
        norms = torch.stack([clip.norm() for clip in self.clippers.values()])
        muon_finite = torch.tensor(True, device=norms.device)
        if self.v30_dynamics and self.muon_params:
            mgrads = [p.grad for p in self.muon_params if p.grad is not None]
            if mgrads:
                muon_norm = torch.linalg.vector_norm(torch.stack([n.float() for n in torch._foreach_norm(mgrads)]))
                muon_finite = torch.isfinite(muon_norm)
        # One explicit finite guard before mutating any EMA, momentum or model parameter.
        if not bool(torch.isfinite(norms).all() & muon_finite & torch.isfinite(loss)):
            raise FloatingPointError(f"Nonfinite loss or gradient at update {rates.step}")
        for clip, gnorm in zip(self.clippers.values(), norms.unbind(), strict=True):
            clip.apply(gnorm)
        for opt in self.parts.values():
            opt.step()
        ctrl_lr = ref.ADAM_PEAK*rates.factor*rates.multiplier("control", 8.)
        for logit in self.id_logits:
            logit.sub_((logit-2.5).clamp_min(0.), alpha=0.004*ctrl_lr)
        if self.sem_biases:
            torch._foreach_mul_(self.sem_biases, 1.-0.01*ctrl_lr)
        if self.v30_dynamics and self.hc_projs:
            e5_anchor_hc_projs_(self.hc_projs, ctrl_lr)
        self.model.commit_usage(moe_counts, sem_counts, rate=rates.bias_rate)
        if (self.v30_dynamics and not self.model.mtp_only and sem_gates is not None
                and hasattr(self.model, "reader_gate_ema")):
            self.model.reader_gate_ema.lerp_(
                sem_gates.to(device=self.model.reader_gate_ema.device, dtype=torch.float32), 0.05
            )
        self.completed = rates.step
        self.swa.record(self.model, rates.step)
        return norms

    def clip_report(self):
        return {key: float(c.fires/c.steps.clamp_min(1)) for key, c in self.clippers.items()}

    def state_dict(self):
        return dict(
            version=1,
            v30_dynamics=self.v30_dynamics,
            completed=self.completed,
            schedule=asdict(self.schedule),
            layout=self.layout,
            parts={key: opt.state_dict() for key, opt in self.parts.items()},
            zclip={key: c.state_dict() for key, c in self.clippers.items()},
            swa=self.swa.state_dict(),
            reader_gate_ema=(
                self.model.reader_gate_ema.detach().cpu().clone()
                if hasattr(self.model, "reader_gate_ema") else None
            ),
        )

    def load_state_dict(self, state):
        if (state["version"] != 1 or bool(state.get("v30_dynamics", False)) != self.v30_dynamics
                or state["layout"] != self.layout
                or state["schedule"] != asdict(self.schedule) or set(state["parts"]) != set(self.parts)
                or set(state["zclip"]) != set(self.clippers)):
            raise ValueError("Incompatible optimizer contract")
        for key, opt in self.parts.items():
            opt.load_state_dict(state["parts"][key])
        self._refresh()
        for key, c in self.clippers.items():
            c.load_state_dict(state["zclip"][key])
        self.swa.load_state_dict(state["swa"], self.model)
        if hasattr(self.model, "reader_gate_ema") and state.get("reader_gate_ema") is not None:
            self.model.reader_gate_ema.copy_(
                state["reader_gate_ema"].to(device=self.model.reader_gate_ema.device,
                                            dtype=self.model.reader_gate_ema.dtype)
            )
        self.completed = state["completed"]
        if self.completed:
            self.schedule.at(self.completed).apply_regularizers(self.model)

