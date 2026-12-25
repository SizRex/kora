"""Kora v2.7 (Wave 11) Optimizer Factory with Strict Anti-Blowup Ownership & Hydrogen D1-D5 Dynamics.

Guarantees:
1. ZERO new Wave 11 architecture parameters enter H5's 8x LR control bucket (all Z1-Z5 run at 1x AdamW).
2. Z1 removes semantic.*.gate* from 8x control (only log_tau stays in control; query/out stay in NorMuon).
3. Exact r % 32 == 0 NorMuon alignment across all groups (including D5 (2, 32, d) pointer split).
4. Exact 1-to-1 parameter ownership across AdamW + NorMuon + BalancedNesterov.
5. Full support for Hydrogen D1 (SoftCenterVocabSinkhorn), D2 (BoundedControlTaper + prior anchor),
   D3 (Monotonic C1 tail polish 0.020 + HorizonCappedTriangularCPUSWA), D4 (ZeroSync DisjointDeviceZClip),
   and D5 (pointer.{q,k,v} (2,32,d) split + pointer.v wd=0.01 + sparse beta2=0.99).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_V25_DIR = _ROOT / "kora_v25"
_V26_DIR = _ROOT / "kora_v27"
for _p in (str(_V26_DIR), str(_V25_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v11_core  # noqa: E402
import v11_optim  # noqa: E402
import v25_optim  # noqa: E402
import v26_optim  # noqa: E402

apply_v27_cooldown = v26_optim.apply_v26_cooldown
GatedCPUSWA = v26_optim.GatedCPUSWA

_CTRL_VEC_SUFFIXES = (".gate.weight", ".gate_ctx.weight", ".query")


def _is_v27_new_param(name: str) -> bool:
    if name.startswith("semantic.") and name.endswith(
        (".read_w", ".gate_ctx.weight", ".gate_q", ".gate_r", ".w_match", ".w_sharp", ".gate_b", ".res_scale")
    ):
        return True
    if name in ("memory.slice_log_w", "memory.site_scale"):
        return True
    if name.startswith("emb_adapter."):
        return True
    if name.startswith("layers.") and name.endswith((".band_proj.weight", ".band_beta", ".band_delta", ".sib_mix")):
        return True
    if name.startswith("layers.") and name.endswith(".experts.router_boost"):
        return True
    return False


def _is_v27_wd01_param(name: str) -> bool:
    if name.startswith("semantic.") and name.endswith((".gate_ctx.weight", ".gate_q", ".gate_r")):
        return True
    if name in ("emb_adapter.u_proj", "emb_adapter.v_proj"):
        return True
    if name.startswith("layers.") and name.endswith(".experts.router_boost"):
        return True
    return False


def _is_v27_nodecay_param(name: str) -> bool:
    if name.startswith("semantic.") and name.endswith(
        (".read_w", ".w_match", ".w_sharp", ".gate_b", ".res_scale")
    ):
        return True
    if name in ("memory.slice_log_w", "memory.site_scale"):
        return True
    if name in ("emb_adapter.emb_cone_logit", "emb_adapter.gain"):
        return True
    if name.startswith("layers.") and name.endswith((".band_beta", ".band_delta", ".sib_mix")):
        return True
    return False


# ---------------------------------------------------------------------------
# D1: SoftCenterVocabSinkhorn (tied_vocab only; static_engram stays native)
# ---------------------------------------------------------------------------

@torch.no_grad()
def sinkhorn_step_v27(
    opt_sink,
    p3_optim=None,
    *,
    use_d1: bool = False,
    vocab_rows: int = v11_core.V,
    snr_k: float = 0.25,
    mean_relax: float = 0.10,
) -> None:
    if opt_sink is None:
        return
    for group in opt_sink.param_groups:
        grp_name = group.get("group", "")
        beta = float(group["momentum"])
        wd = float(group["weight_decay"])
        rate = float(group["lr"]) * float(group["gamma"])
        for p in group["params"]:
            if p.grad is None:
                continue
            state = opt_sink.state[p]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                state["step"] = 0
            mom = state["momentum_buffer"]
            is_tied_vocab = use_d1 and grp_name == "tied_vocab" and p.size(0) >= vocab_rows
            if is_tied_vocab:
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

            if is_tied_vocab:
                w_v = p.data[:vocab_rows].float()
                mu_post = w_v.mean(dim=0, keepdim=True)
                drift = mu_post - mu_pre
                w_v.sub_(drift)
                if mean_relax > 0.0:
                    w_v.add_(mu_post - drift, alpha=-(mean_relax * rate))
                p.data[:vocab_rows].copy_(w_v.to(p.dtype))
            state["step"] += 1


# ---------------------------------------------------------------------------
# D2: BoundedControlTaper & Prior Logit Anchor
# ---------------------------------------------------------------------------

def _apply_d2_control_partition(opt, named_params: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    id_to_name = {id(p): n for n, p in named_params.items()}
    id_logits, sem_biases = [], []
    new_groups = []
    for g in opt.adamw.param_groups:
        if g.get("group") != "control":
            new_groups.append(g)
            continue
        ctrl_vec_ps, ctrl_scalar_ps = [], []
        for p in g["params"]:
            nm = id_to_name.get(id(p), "")
            if nm.endswith(".identity_logit"):
                id_logits.append(p)
            elif nm.startswith("semantic.") and nm.endswith((".gate.bias", ".gate_ctx.bias")):
                sem_biases.append(p)
            if nm.endswith(_CTRL_VEC_SUFFIXES) and p.numel() >= 64:
                ctrl_vec_ps.append(p)
            else:
                ctrl_scalar_ps.append(p)
        if ctrl_scalar_ps:
            g["params"] = ctrl_scalar_ps
            new_groups.append(g)
        if ctrl_vec_ps:
            new_groups.append(
                {
                    **g,
                    "group": "control_vec",
                    "params": ctrl_vec_ps,
                    "lr": v11_optim.ADAM_PEAK * 4.0,
                    "mult": 4.0,
                    "weight_decay": 0.015,
                }
            )
    opt.adamw.param_groups = new_groups
    opt.refresh()
    return id_logits, sem_biases


@torch.no_grad()
def d2_anchor_control_logits_(opt, ctrl_lr: float) -> None:
    id_logits = getattr(opt, "_d2_id_logits", ())
    sem_biases = getattr(opt, "_d2_sem_biases", ())
    if id_logits:
        alpha_id = 0.004 * ctrl_lr
        for p in id_logits:
            excess = (p.data.float() - 2.5).clamp_min(0.0)
            p.data.sub_((alpha_id * excess).to(p.dtype))
    if sem_biases:
        alpha_sb = 0.01 * ctrl_lr
        torch._foreach_mul_(list(sem_biases), 1.0 - alpha_sb)


# ---------------------------------------------------------------------------
# D3: Monotonic C1 Tail Polish (0.020, power=1.8) + HorizonCappedTriangularCPUSWA
# ---------------------------------------------------------------------------

def schedule_factor_v27(step: int, steps: int, flags: frozenset[str]) -> float:
    if "d3" in flags:
        warm = max(1, min(steps // 3, max(50, round(0.03 * steps))))
        if step <= warm:
            return step / warm
        cos_val = math.cos(math.pi * max(0, step - warm) / max(1, steps - warm))
        base = 0.55 + 0.45 * cos_val
        p = step / steps
        if p <= 0.85:
            return base
        u = min(1.0, (p - 0.85) / 0.15)
        s_u = 0.5 * (1.0 - math.cos(math.pi * (u**1.8)))
        scale = 1.0 - (1.0 - 0.020 / 0.10) * s_u
        return base * scale
    return v26_optim.schedule_factor_v26(step, steps, flags)


def group_mult_v27(group: dict, step: int, steps: int, tokens_per_step: int, flags: frozenset[str]) -> float:
    if "d2" in flags:
        base = float(group["mult"])
        gname = group.get("group")
        if gname not in ("canon", "control", "control_vec"):
            return base
        wake_tokens = min(4_000_000_000.0, 0.70 * steps * tokens_per_step)
        start_tokens = 0.15 * wake_tokens
        cur_tokens = step * tokens_per_step
        if cur_tokens <= start_tokens:
            return base
        u = min(1.0, (cur_tokens - start_tokens) / max(1.0, wake_tokens - start_tokens))
        s = 0.5 * (1.0 - math.cos(math.pi * u))
        end_mult = 2.5 if gname == "canon" else 1.5
        return base + (end_mult - base) * s
    return v26_optim.group_mult_v26(group, step, steps, tokens_per_step, flags)


class HorizonCappedTriangularCPUSWA:
    """D3: Zero-GPU-overhead CPU SWA with capped window W<=128 and linear/quadratic triangular candidates."""

    def __init__(self, steps: int, *, frac: float = 0.015, max_steps: int = 128, max_snaps: int = 16):
        self.steps = int(steps)
        win = max(16, min(max_steps, round(frac * steps)))
        self.start = max(1, steps - win)
        self.stride = max(1, round(win / max(1, max_snaps)))
        self.snaps: list[tuple[int, dict[str, torch.Tensor]]] = []

    @torch.no_grad()
    def maybe_record(self, model, step_1based: int) -> bool:
        if step_1based < self.start or ((step_1based - self.start) % self.stride != 0 and step_1based != self.steps):
            return False
        cpu_sd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        self.snaps.append((len(self.snaps) + 1, cpu_sd))
        return True

    @torch.no_grad()
    def evaluate_and_gate(self, model, raw_mix_bpb: float, probe_fn) -> dict:
        if len(self.snaps) < 2:
            return dict(
                accepted=False,
                candidate="raw",
                snapshots=len(self.snaps),
                raw_bpb=raw_mix_bpb,
                swa_bpb=raw_mix_bpb,
            )
        dev = next(model.parameters()).device
        raw_sd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        best_name, best_bpb, best_sd = "raw", raw_mix_bpb, raw_sd
        cand_scores = {}
        for cname, p_exp in (("tri_linear", 1.0), ("tri_quad", 2.0)):
            ws = [float(k) ** p_exp for k, _ in self.snaps]
            wsum = sum(ws)
            avg = {k: torch.zeros_like(t, dtype=torch.float32) for k, t in raw_sd.items()}
            for w_k, (_, snap) in zip(ws, self.snaps, strict=True):
                for k in avg:
                    avg[k].add_(snap[k].float(), alpha=w_k / wsum)
            cand_sd = {k: avg[k].to(dtype=raw_sd[k].dtype) for k in raw_sd}
            model.load_state_dict({k: v.to(device=dev) for k, v in cand_sd.items()}, strict=True)
            bpb = float(probe_fn())
            cand_scores[cname] = round(bpb, 6)
            if bpb < best_bpb:
                best_name, best_bpb, best_sd = cname, bpb, cand_sd
        model.load_state_dict({k: v.to(device=dev) for k, v in best_sd.items()}, strict=True)
        return dict(
            accepted=(best_name != "raw"),
            candidate=best_name,
            snapshots=len(self.snaps),
            raw_bpb=raw_mix_bpb,
            swa_bpb=best_bpb,
            candidates=cand_scores,
        )


# ---------------------------------------------------------------------------
# D4: ZeroSyncDeviceZClip (two-domain route 0.55 vs trunk 0.85, zero .item())
# ---------------------------------------------------------------------------

class DisjointDeviceZClip:
    """D4: Zero-host-sync, CUDA-Graph-safe, device-resident winsorized ZClip."""

    def __init__(
        self,
        device: torch.device,
        *,
        alpha: float = 0.97,
        z_thresh: float = 2.5,
        max_clip: float = 0.85,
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
        thresh = self.mu + self.z_thresh * self.m2.clamp_min(1e-12).sqrt()
        dyn_max = torch.where(
            active & (gnorm > thresh),
            thresh.clamp_max(self.max_clip),
            gnorm.new_full((), self.max_clip),
        )
        scale = (dyn_max / gnorm.clamp_min(self.eps)).clamp_max(1.0)
        torch._foreach_mul_(grads, scale)
        winsor = torch.minimum(gnorm, torch.where(active, thresh, gnorm))
        new_mu = torch.where(is_first, winsor, self.alpha * self.mu + (1.0 - self.alpha) * winsor)
        diff = winsor - new_mu
        new_m2 = torch.where(is_first, torch.zeros_like(winsor), self.alpha * self.m2 + (1.0 - self.alpha) * diff * diff)
        self.mu.copy_(new_mu)
        self.m2.copy_(new_m2)
        return gnorm


def partition_d4_params(model, opt) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    route_groups = {"matrix", "control", "control_vec", "canon", "bridge", "w11_wd01"}
    route_ids = {id(p) for g in opt.adamw.param_groups if g.get("group") in route_groups for p in g["params"]}
    route_ps = [p for p in model.parameters() if id(p) in route_ids]
    trunk_ps = [p for p in model.parameters() if id(p) not in route_ids]
    return route_ps, trunk_ps


# ---------------------------------------------------------------------------
# D5: PrecondSubspaceBalance ((2,32,d) pointer.{q,k,v} + v wd=0.01 + beta2=0.99)
# ---------------------------------------------------------------------------

def _apply_d5_preconditioning(model, opt) -> None:
    if getattr(model, "balanced", False):
        pv = model.pointer.v.weight
        split_2x32 = ((2, 32, model.c.d),)
        if min(split_2x32[0][-2], split_2x32[0][-1]) % 32 != 0:
            raise RuntimeError(f"D5 pointer split violates r % 32 == 0: {split_2x32}")
        new_muon = []
        pv_group = None
        for g in opt.muon.param_groups:
            ps = g["params"]
            if g.get("shape") == tuple(pv.shape):
                qk = [p for p in ps if p is not pv]
                if qk:
                    g["params"] = qk
                    g["split"] = split_2x32
                    new_muon.append(g)
                if any(p is pv for p in ps):
                    pv_group = {
                        **g,
                        "split": split_2x32,
                        "params": [pv],
                        "weight_decay": 0.01,
                    }
            else:
                new_muon.append(g)
        if pv_group is not None:
            new_muon.append(pv_group)
        opt.muon.param_groups = new_muon

    for g in opt.adamw.param_groups:
        if g.get("group") == "values":
            g["betas"] = (0.90, 0.99)
            g["eps"] = 1e-6
            g["weight_decay"] = 0.005
        elif g.get("group") == "keys":
            g["betas"] = (0.90, 0.99)
            g["eps"] = 1e-6
    opt.refresh()


# ---------------------------------------------------------------------------
# Unified Builder
# ---------------------------------------------------------------------------

def build_v27_optimizer(model, dev=None, *, peak: float = v11_optim.MUON_PEAK) -> v26_optim.V26HybridOptimizer:
    """Build exact Kora v2.7 optimizer with strict Wave 11 anti-blowup partitioning and D1-D5."""
    if dev is None:
        dev = model.emb.weight.device
    v26 = getattr(model, "v26_flags", frozenset())
    flags = getattr(model, "v27_flags", v26)

    groups = {"matrix": [], "nodecay": [], "w11_wd01": [], "values": [], "keys": []}
    for name, p in model.named_parameters():
        if name.startswith("memory.tables.") or name.endswith(".values.weight"):
            key = "values"
        elif name.endswith((".k1", ".k2", ".u", ".u2")):
            key = "keys"
        elif _is_v27_wd01_param(name):
            key = "w11_wd01"
        elif (
            _is_v27_nodecay_param(name)
            or p.ndim <= 1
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
        ("w11_wd01", 1.0, 0.01),
        ("values", 5.0, 0.0),
        ("keys", 2.0, 0.0),
    )
    adam = [
        dict(group=k, params=groups[k], lr=v11_optim.ADAM_PEAK * mult, mult=mult, weight_decay=wd)
        for k, mult, wd in spec
        if groups[k]
    ]

    hidden = {}
    identities = set()
    for name, p in model.named_parameters():
        if v11_optim.STACKED.fullmatch(name) or v26_optim.V26_TRIMEM_HIDDEN.fullmatch(name):
            layout = tuple(v26_optim._logical_shapes_v26(model, name, p, v26))
            split = layout if p.ndim == 2 and (len(layout) != 1 or layout[0][0] != 1) else ()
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

    canon_ps = [p for n, p in named.items() if ".canon." in n and n.endswith(".weight")]
    add_group("canon", canon_ps, mult=10.0, wd=0.0)

    if "p2" in v26 and "pointer.bridge.weight" in named:
        add_group("bridge", [named["pointer.bridge.weight"]], mult=1.0, wd=0.0)

    ctrl_names = [n for n in named if v26_optim._is_v26_control(n, v26) and not _is_v27_new_param(n)]
    add_group("control", [named[n] for n in ctrl_names], mult=8.0, wd=0.0)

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

    opt = v26_optim.V26HybridOptimizer(adam, muon, dev, balanced, subtable_sparse=use_j4)

    # Apply Hydrogen D2 & D5 partitions cleanly on top
    if "d2" in flags:
        opt._d2_id_logits, opt._d2_sem_biases = _apply_d2_control_partition(opt, named)
    else:
        opt._d2_id_logits, opt._d2_sem_biases = [], []

    if "d5" in flags:
        _apply_d5_preconditioning(model, opt)

    # Exact 1-to-1 parameter ownership assertion
    owned = [id(p) for g in opt.param_groups for p in g["params"]]
    expected = [id(p) for p in model.parameters()]
    if len(owned) != len(set(owned)) or set(owned) != set(expected):
        raise RuntimeError(
            f"Optimizer ownership mismatch: owned={len(owned)} unique={len(set(owned))} model={len(expected)}"
        )

    id_to_name = {id(p): n for n, p in named.items()}
    for g in opt.param_groups:
        if g["group"] in ("control", "control_vec", "muon"):
            for p in g["params"]:
                nm = id_to_name[id(p)]
                if _is_v27_new_param(nm):
                    raise RuntimeError(f"Wave 11 param {nm} illegally assigned to {g['group']}")
    return opt
