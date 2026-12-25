"""Kora v2.6 Optimizer, Schedule, Cooldown, ZClip & Gated-SWA Engine (J1-J5 + P1-P5 + Q1-Q5)."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import torch

_V25_DIR = Path(__file__).resolve().parent.parent / "kora_v25"
if str(_V25_DIR) not in sys.path:
    sys.path.insert(0, str(_V25_DIR))

import v11_optim  # noqa: E402
import v25_optim  # noqa: E402

V26_TRIMEM_HIDDEN = re.compile(
    r"(?:"
    r"layers\.\d+\.(?:q|kv|out|up|down|chan_gate)"
    r"|memory\.(?:out|ctx_key)\.\d+"
    r"|semantic\.\d+\.(?:query|out)"
    r"|pointer\.(?:[qkv]|copy_out)"
    r")\.weight"
)


def _subtable_sparse_sinkhorn_step(
    p_data: torch.Tensor,
    grad: torch.Tensor,
    mom: torch.Tensor,
    lr_g: float,
    *,
    beta: float = 0.95,
    beta_lazy: float = 0.99,
    wd: float = 0.005,
    n_sub: int = 4,
    steps: int = v11_optim.BALANCE_K,
) -> dict[str, int]:
    """J4: Subtable-isolated [4, N, 16] lazy sparse Sinkhorn on static_engram ONLY."""
    w = p_data.float().view(n_sub, -1, p_data.size(-1))
    g = grad.float().view_as(w)
    m = mom.view_as(w)
    g_norm = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
    hit = g_norm > 0.0
    m_hit = m * beta + g * (1.0 - beta)
    m.copy_(torch.where(hit, m_hit, m * beta_lazy))
    look = torch.lerp(g, m, beta)
    u = look.masked_fill(~hit, 0.0)
    for i in range(steps):
        dim = -1 if (i % 2 == 0) else -2
        u = u / (torch.linalg.vector_norm(u, dim=dim, keepdim=True) + v11_optim.BALANCE_EPS)
    direction = u * math.sqrt(u.size(-1))
    if wd:
        src = torch.where((w * direction) > 0.0, w, 0.0)
        w.add_(src, alpha=-(lr_g * wd))
    w.add_(direction, alpha=-lr_g)
    p_data.copy_(w.view_as(p_data).to(p_data.dtype))
    return dict(hit_rows=int(hit.sum().item()), updated_rows=int((direction.abs().sum(-1) > 0).sum().item()))


class SubtableBalancedNesterov(torch.optim.Optimizer):
    """J4 Sinkhorn: tied_vocab uses exact baseline BalancedNesterov; static_engram uses [4,N,16] lazy sparse."""

    def __init__(self, groups):
        super().__init__(
            groups,
            dict(
                momentum=0.95,
                beta_lazy=0.99,
                weight_decay=0.0,
                gamma=v11_optim.SINK_GAMMA,
                subtable_sparse=False,
                n_sub=4,
            ),
        )
        self.last_stats: dict[str, int] = {}

    @torch.no_grad()
    def step(self):
        hit_total = upd_total = 0
        for group in self.param_groups:
            beta = group["momentum"]
            wd = group["weight_decay"]
            gamma = group["gamma"]
            lr_g = group["lr"] * gamma
            sparse = bool(group.get("subtable_sparse", False))
            beta_lazy = float(group.get("beta_lazy", 0.99))
            n_sub = int(group.get("n_sub", 4))
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                mom = state["momentum_buffer"]
                if sparse:
                    st = _subtable_sparse_sinkhorn_step(
                        p.data,
                        p.grad,
                        mom,
                        lr_g,
                        beta=beta,
                        beta_lazy=beta_lazy,
                        wd=wd,
                        n_sub=n_sub,
                    )
                    hit_total += st["hit_rows"]
                    upd_total += st["updated_rows"]
                else:
                    # Exact v11_optim.BalancedNesterov for tied_vocab (NEVER touch emb.weight!)
                    g = p.grad.float()
                    mom.lerp_(g, 1.0 - beta)
                    look = torch.lerp(g, mom, beta)
                    direction = v11_optim.balance_direction(look)
                    if wd:
                        src = v11_optim.cautious_source(p.data.float(), direction)
                        p.add_(src, alpha=-(lr_g * wd))
                    p.add_(direction, alpha=-lr_g)
        self.last_stats = dict(hit_rows=hit_total, updated_rows=upd_total)


def _is_v26_control(name: str, v26: frozenset[str]) -> bool:
    if v25_optim._is_h5_control(name):
        return True
    # P4 canonical match scalars belong alongside beta1/beta2
    if name in ("pointer.beta3", "pointer.beta4"):
        return True
    # J4: N4 DualCopyDoc + G3 DepthBackout control rescue
    if "j4" in v26:
        if name in (
            "pointer.head_ctrl.weight",
            "pointer.head_ctrl.bias",
            "pointer.w_sharp",
            "pointer.u_cmp",
            "pointer.self_bias_1",
            "pointer.qn_w",
            "pointer.kn_w",
            "backout_lam",
            "backout_beta",
            "ptr_backout_beta",
            "ptr_backout_mu",
        ):
            return True
    # Q1: OctaSemReader control params
    if name.startswith("semantic.") and name.endswith(
        (".gate_ctx.weight", ".gate_ctx.bias", ".gate_val", ".tan_scale", ".eta", ".w_match", ".w_sharp")
    ):
        return True
    # Q2: CopyCtxReadout scalar gates
    if name == "pointer.copy_out_ctrl":
        return True
    # Q3: ContextKeyedEngram per-slice gates & modulation
    if name.startswith("memory.") and any(
        k in name for k in (".mod_gain.", ".slice_log_tau.", ".slice_bias.")
    ):
        return True
    # Q4: GramSchmidtDepthRoute & G3+ readout scalars
    if name.startswith("depth.") and name.endswith((".cos_gamma", ".back_lam", ".back_gs")):
        return True
    if name in ("backout_gs", "backout_beta_cos"):
        return True
    # Q5: KroneckerAttnGate per-head polarity tensor
    if name.startswith("layers.") and name.endswith(".chan_pol"):
        return True
    return False


def _logical_shapes_v26(model, name: str, p: torch.Tensor, v26: frozenset[str]):
    if v11_optim.STACKED.fullmatch(name):
        return [tuple(p.shape)]
    if model.balanced:
        if name.endswith(".q.weight") and name.startswith("layers."):
            return [(model.c.heads, model.c.head, model.c.d)]
        if name.endswith(".kv.weight"):
            return [(model.c.kv, model.c.head, model.c.d), (1, model.c.kv * model.c.head, model.c.d)]
        if name.startswith("semantic.") and name.endswith(".query.weight"):
            # Both 4-head (2*4, 32, d) and Q1 8-head (8, 32, d) have exact shape (8, 32, d)!
            return [(2 * model.c.sem_heads, model.c.sem_key, model.c.d)]
        if "j4" in v26 and name in ("pointer.q.weight", "pointer.k.weight"):
            return [(2, 32, model.c.d)]
    return [(1, *p.shape)]


class V26HybridOptimizer:
    def __init__(self, adam, muon, dev, balanced, *, subtable_sparse: bool = False):
        self.adamw = torch.optim.AdamW(adam, betas=(0.9, 0.95), fused=dev.type == "cuda")
        self.muon = v11_optim.Muon(muon)
        if balanced:
            self.sinkhorn = (
                SubtableBalancedNesterov(balanced) if subtable_sparse else v11_optim.BalancedNesterov(balanced)
            )
        else:
            self.sinkhorn = None
        self.subtable_sparse = subtable_sparse
        self.refresh()

    def refresh(self):
        self.parts = dict(adamw=self.adamw, muon=self.muon)
        if self.sinkhorn is not None:
            self.parts["sinkhorn"] = self.sinkhorn
        self.param_groups = [group for part in self.parts.values() for group in part.param_groups]

    def step(self):
        self.muon.step()
        if self.sinkhorn is not None:
            self.sinkhorn.step()
        self.adamw.step()

    def zero_grad(self, set_to_none=True):
        for part in self.parts.values():
            part.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {k: part.state_dict() for k, part in self.parts.items()}

    def load_state_dict(self, state):
        if set(self.parts) != set(state):
            raise ValueError("optimizer layout mismatch")
        for k, part in self.parts.items():
            part.load_state_dict(state[k])
        self.refresh()


def build_v26_optimizer(model, dev=None, *, peak: float = v11_optim.MUON_PEAK) -> V26HybridOptimizer:
    """Build exact Kora v2.6 optimizer with r % 32 == 0 NorMuon alignment and 1-to-1 ownership."""
    if dev is None:
        dev = model.emb.weight.device
    v26 = getattr(model, "v26_flags", frozenset())

    # Base AdamW buckets
    groups = {"matrix": [], "nodecay": [], "values": [], "keys": []}
    for name, p in model.named_parameters():
        if name.startswith("memory.tables.") or name.endswith(".values.weight"):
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
    adam = [
        dict(group=key, params=ps, lr=v11_optim.ADAM_PEAK * mult, mult=mult, weight_decay=wd)
        for (key, ps), mult, wd in zip(groups.items(), (1, 1, 5, 2), (0.03, 0.0, 0.0, 0.0), strict=True)
        if ps
    ]

    # NorMuon partition (always H2 + Q2/Q3/Q5 2D projections, all r % 32 == 0!)
    hidden = {}
    identities = set()
    for name, p in model.named_parameters():
        if v11_optim.STACKED.fullmatch(name) or V26_TRIMEM_HIDDEN.fullmatch(name):
            layout = tuple(_logical_shapes_v26(model, name, p, v26))
            split = layout if p.ndim == 2 and (len(layout) != 1 or layout[0][0] != 1) else ()
            # Enforce ROCm _MuonPlan & Blackwell ConsolidatedFastMuon alignment
            for sh in layout:
                r = min(sh[-2], sh[-1])
                if r % 32 != 0:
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

    # C1 (always active in v2.5+): canon weights mult=10, wd=0
    canon_ps = [p for n, p in named.items() if ".canon." in n and n.endswith(".weight")]
    add_group("canon", canon_ps, mult=10.0, wd=0.0)

    # P2 CopyBridge: zero-init W_b in AdamW with wd=0 (Opus 5.5 spec)
    if "p2" in v26 and "pointer.bridge.weight" in named:
        add_group("bridge", [named["pointer.bridge.weight"]], mult=1.0, wd=0.0)

    # H5 + J4 + P4 + Q1-Q5 control plane (mult=8, wd=0; tapered to 2.0 under J1)
    ctrl_ps = [p for n, p in named.items() if _is_v26_control(n, v26)]
    add_group("control", ctrl_ps, mult=8.0, wd=0.0)

    # Sinkhorn groups: emb.weight + memory.tables.{0,1}.weight
    tied = [model.emb.weight]
    tables = [table.weight for table in model.memory.tables]
    v25_optim._move_params(adam, {id(p) for p in tied + tables})
    adam = [g for g in adam if g["params"]]

    use_j4 = "j4" in v26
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
            weight_decay=0.005 if use_j4 else 0.0,
            gamma=v11_optim.SINK_GAMMA,
            momentum=0.95,
            beta_lazy=0.99,
            subtable_sparse=use_j4,
            n_sub=4,
        ),
    ]

    opt = V26HybridOptimizer(adam, muon, dev, balanced, subtable_sparse=use_j4)
    all_ps = list(model.parameters())
    seen = [id(p) for g in opt.param_groups for p in g["params"]]
    if len(seen) != len(all_ps) or set(seen) != {id(p) for p in all_ps}:
        raise RuntimeError(
            f"v2.6 optimizer ownership mismatch: seen={len(seen)} unique={len(set(seen))} model={len(all_ps)}"
        )
    return opt


# ---------------------------------------------------------------------------
# J1 / J2 / J3 / J5 Dynamics Helpers (Zero-Graph-Break, Scale-Invariant)
# ---------------------------------------------------------------------------

def _ramp(p: float, start: float, end: float) -> float:
    if p <= start:
        return 0.0
    if p >= end:
        return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * (p - start) / (end - start)))


def schedule_factor_v26(step: int, steps: int, v26: frozenset[str]) -> float:
    """Global LR multiplier combining baseline cosine, J1 phased valley, and J3a tail polish."""
    warm = max(1, min(steps // 3, max(50, round(0.03 * steps))))
    if step <= warm:
        return step / warm
    p = step / steps
    use_j1 = "j1" in v26
    use_j3 = "j3" in v26
    if use_j1:
        if p <= 0.25:
            base = 1.0
        elif p <= 0.70:
            u = (p - 0.25) / 0.45
            base = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * u))
        else:
            u = (p - 0.70) / 0.30
            base = 0.08 + 0.17 * 0.5 * (1.0 + math.cos(math.pi * u))
        if use_j3 and p > 0.85:
            # Smoothly replace final 15% tail from eta(0.85)=0.165 -> 0.045
            eta_85 = 0.08 + 0.17 * 0.5 * (1.0 + math.cos(math.pi * (0.85 - 0.70) / 0.30))
            u = (p - 0.85) / 0.15
            return 0.045 + (eta_85 - 0.045) * 0.5 * (1.0 + math.cos(math.pi * u))
        return base
    # Standard v2.5 cosine to 0.10
    cos_val = math.cos(math.pi * max(0, step - warm) / max(1, steps - warm))
    base = 0.55 + 0.45 * cos_val
    if use_j3 and p > 0.85:
        step_85 = 0.85 * steps
        eta_85 = 0.55 + 0.45 * math.cos(math.pi * max(0.0, step_85 - warm) / max(1, steps - warm))
        u = (p - 0.85) / 0.15
        return 0.045 + (eta_85 - 0.045) * 0.5 * (1.0 + math.cos(math.pi * u))
    return base


def group_mult_v26(group: dict, step: int, steps: int, tokens_per_step: int, v26: frozenset[str]) -> float:
    base = float(group["mult"])
    if "j1" not in v26 or group.get("group") not in ("canon", "control"):
        return base
    wake_tokens = min(6_000_000_000.0, 0.70 * steps * tokens_per_step)
    start_tokens = (0.25 / 0.70) * wake_tokens
    cur_tokens = step * tokens_per_step
    if cur_tokens <= start_tokens:
        return base
    if cur_tokens >= wake_tokens:
        return 2.0
    u = (cur_tokens - start_tokens) / max(1.0, wake_tokens - start_tokens)
    return 2.0 + (base - 2.0) * 0.5 * (1.0 + math.cos(math.pi * u))


@torch.no_grad()
def apply_v26_cooldown(model, opt, p: float, lr_factor: float):
    """Apply H3 (v2.5 baseline) or J2 (H3+ full cooldown) in-place with zero graph breaks."""
    v26 = getattr(model, "v26_flags", frozenset())
    if "j2" in v26:
        c_drop = _ramp(p, 0.70, 0.95)
        c_tail = _ramp(p, 0.75, 1.00)
        model.memory.drop_buf.fill_(0.15 * (1.0 - c_drop))
        model.pointer.drop_buf.fill_(0.10 * (1.0 - c_drop))
        model.anchor_buf.fill_(0.08 - 0.075 * c_tail)
        model.z_loss_buf.fill_(1e-4 - 8e-5 * c_tail)
        mu = 0.95 - 0.10 * c_tail
        for g in opt.muon.param_groups:
            g["momentum"] = mu
        bias_rate = 0.0 if p > 0.98 else 0.025 * max(0.10, lr_factor)
        for i in model.sites:
            model.layers[i].experts.bias_rate = bias_rate
        for r in model.semantic.values():
            r.bias_rate = bias_rate
    else:
        c = _ramp(p, 0.80, 1.00)
        model.memory.drop_buf.fill_(0.15 * (1.0 - c))
        model.pointer.drop_buf.fill_(0.10 * (1.0 - c))
        model.anchor_buf.fill_(0.08 - 0.07 * c)


class ZClipFilter:
    """J5: Adaptive spike ZClip with 3.5-sigma outlier immunity (zero extra backward pass)."""

    def __init__(self, warmup: int = 50, beta: float = 0.98, z_clip: float = 2.5, z_outlier: float = 3.5):
        self.warmup = warmup
        self.beta = beta
        self.z_clip = z_clip
        self.z_outlier = z_outlier
        self.step_count = 0
        self.mu = 0.0
        self.var = 0.0
        self.clips = 0
        self.outliers = 0

    @torch.no_grad()
    def clip(self, params) -> tuple[torch.Tensor, float]:
        plist = [p for p in params if p.grad is not None]
        raw_t = torch.nn.utils.clip_grad_norm_(plist, float("inf"))
        raw = float(raw_t.item())
        if not math.isfinite(raw):
            return raw_t, 1.0
        self.step_count += 1
        if self.step_count <= self.warmup:
            if self.step_count == 1:
                self.mu = raw
                self.var = 0.0
            else:
                delta = raw - self.mu
                self.mu += delta / self.step_count
                self.var = ((self.step_count - 1) * self.var + delta * (raw - self.mu)) / self.step_count
            thresh = 1.0
        else:
            sigma = math.sqrt(max(self.var, 0.0) + 1e-8)
            thresh = min(1.0, self.mu + self.z_clip * sigma)
            if raw <= self.mu + self.z_outlier * sigma:
                d = raw - self.mu
                self.mu = self.beta * self.mu + (1.0 - self.beta) * raw
                self.var = self.beta * self.var + (1.0 - self.beta) * (d * (raw - self.mu))
            else:
                self.outliers += 1
        if raw > thresh and raw > 0.0:
            scale = thresh / raw
            torch._foreach_mul_([p.grad for p in plist], scale)
            self.clips += 1
        return raw_t, thresh


class GatedCPUSWA:
    """J3: Final 2.5% CPU-offload uniform SWA (0 B extra GPU VRAM) with strict probe non-regression rollback."""

    def __init__(self, steps: int):
        self.start = int(0.975 * steps)
        self.stride = max(1, round(0.0025 * steps))
        self.steps = steps
        self.acc: list[torch.Tensor] | None = None
        self.n = 0

    @torch.no_grad()
    def maybe_record(self, model, step_1based: int) -> bool:
        if step_1based < self.start:
            return False
        if ((step_1based - self.start) % self.stride != 0) and (step_1based != self.steps):
            return False
        cur = [p.detach().float().cpu().clone() for p in model.parameters()]
        if self.acc is None:
            self.acc = cur
            self.n = 1
        else:
            self.n += 1
            inv_n = 1.0 / self.n
            for a, c in zip(self.acc, cur, strict=True):
                a.lerp_(c, inv_n)
        return True

    @torch.no_grad()
    def evaluate_and_gate(self, model, raw_mix_bpb: float, probe_fn) -> dict:
        if self.acc is None or self.n < 2:
            return dict(accepted=False, snapshots=self.n, raw_bpb=raw_mix_bpb, swa_bpb=None)
        raw_backup = [p.detach().clone() for p in model.parameters()]
        for p, avg in zip(model.parameters(), self.acc, strict=True):
            p.copy_(avg.to(device=p.device, dtype=p.dtype))
        swa_mix_bpb = float(probe_fn())
        if swa_mix_bpb < raw_mix_bpb:
            return dict(accepted=True, snapshots=self.n, raw_bpb=raw_mix_bpb, swa_bpb=swa_mix_bpb)
        for p, orig in zip(model.parameters(), raw_backup, strict=True):
            p.copy_(orig)
        return dict(accepted=False, snapshots=self.n, raw_bpb=raw_mix_bpb, swa_bpb=swa_mix_bpb)
