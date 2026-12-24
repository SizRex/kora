"""Kora v2.5 Unified Optimizer Factory: H1 CleanSinkhorn, H2 TriMemNorMuon, H5 ControlWake, C1, G & N Groups."""

from __future__ import annotations

import math
import re

import torch

import v11_optim

TRIMEM_HIDDEN = re.compile(
    r"(?:layers\.\d+\.(?:q|kv|out|up|down)|memory\.out\.\d+|semantic\.\d+\.(?:query|out)|pointer\.[qkv])\.weight"
)


def balance_direction_clean(
    lookahead: torch.Tensor,
    grad_norm: torch.Tensor,
    *,
    steps: int = v11_optim.BALANCE_K,
    tau_g: float = 1e-3,
) -> torch.Tensor:
    """H1 CleanSinkhorn: active-gradient row gating BEFORE alternating Sinkhorn."""
    if steps <= 0 or steps % 2 == 0 or lookahead.ndim != 2:
        raise ValueError("expected a matrix and an odd positive iteration count")
    rho = torch.linalg.vector_norm(lookahead, dim=1, keepdim=True)
    active = (rho > v11_optim.BALANCE_TAU * rho.mean()) & (grad_norm > tau_g * grad_norm.mean())
    u = lookahead.masked_fill(~active, 0.0)
    for i in range(steps):
        length = torch.linalg.vector_norm(u, dim=1 - i % 2, keepdim=True)
        u = u / (length + v11_optim.BALANCE_EPS)
    return u * math.sqrt(u.size(1))


class CleanBalancedNesterov(torch.optim.Optimizer):
    """H1: Active-row Sinkhorn with beta=0.90, steady-state gamma, and cautious weight decay."""

    def __init__(self, groups):
        super().__init__(
            groups,
            dict(momentum=0.90, weight_decay=0.03, gamma=v11_optim.SINK_GAMMA, tau_g=1e-3),
        )

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta = group["momentum"]
            wd = group["weight_decay"]
            gamma = group["gamma"]
            tau_g = group.get("tau_g", 1e-3)
            lr_g = group["lr"] * gamma
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] = 0
                state["step"] += 1
                g = p.grad.float()
                g_norm = torch.linalg.vector_norm(g, dim=1, keepdim=True)
                momentum = state["momentum_buffer"].lerp_(g, 1.0 - beta)
                lookahead = torch.lerp(g, momentum, beta)
                direction = balance_direction_clean(lookahead, g_norm, tau_g=tau_g)
                if wd:
                    source = v11_optim.cautious_source(p.data.float(), direction)
                    p.add_(source, alpha=-(lr_g * wd))
                p.add_(direction, alpha=-lr_g)


def _is_h5_control(name: str) -> bool:
    if name.startswith("depth.") and name.endswith((".query", ".identity_logit", ".value_logits")):
        return True
    if name.startswith("semantic.") and name.endswith((".gate.weight", ".gate.bias", ".log_tau")):
        return True
    if name in (
        "pointer.gate.weight",
        "pointer.gate.bias",
        "pointer.confidence",
        "pointer.log_scale",
        "pointer.beta1",
        "pointer.beta2",
        "pointer.witness.credit",
        "pointer.witness.trust",
    ):
        return True
    if name.startswith("pointer.witness.") and name.endswith((".credit", ".trust")):
        return True
    return False


def _move_params(groups: list[dict], target_ids: set[int]):
    for g in groups:
        g["params"] = [p for p in g["params"] if id(p) not in target_ids]


def _logical_shapes_v25(model, name: str, p: torch.Tensor, h2: bool):
    if v11_optim.STACKED.fullmatch(name):
        return [tuple(p.shape)]
    if model.balanced:
        if name.endswith(".q.weight") and name.startswith("layers."):
            return [(model.c.heads, model.c.head, model.c.d)]
        if name.endswith(".kv.weight"):
            return [(model.c.kv, model.c.head, model.c.d), (1, model.c.kv * model.c.head, model.c.d)]
        if h2 and name.startswith("semantic.") and name.endswith(".query.weight"):
            return [(2 * model.c.sem_heads, model.c.sem_key, model.c.d)]
    return [(1, *p.shape)]


def _partition_v25(model, *, h2: bool, peak: float = v11_optim.MUON_PEAK):
    # Base AdamW buckets
    groups = {"matrix": [], "nodecay": [], "values": [], "keys": []}
    for name, p in model.named_parameters():
        if name.startswith("memory.tables.") or name.endswith(".values.weight"):
            key = "values"
        elif name.endswith((".k1", ".k2", ".u", ".u2")):
            key = "keys"
        elif p.ndim <= 1 or name == "emb.weight" or name in ("pointer.qn_w", "pointer.kn_w"):
            key = "nodecay"
        else:
            key = "matrix"
        groups[key].append(p)
    adam = [
        dict(group=key, params=ps, lr=v11_optim.ADAM_PEAK * mult, mult=mult, weight_decay=wd)
        for (key, ps), mult, wd in zip(groups.items(), (1, 1, 5, 2), (0.03, 0.0, 0.0, 0.0), strict=True)
        if ps
    ]

    # Muon / NorMuon partition (trunk + optional 11 Tri-Memory & Pointer 2D projections for H2)
    hidden_re = TRIMEM_HIDDEN if h2 else v11_optim.HIDDEN
    hidden = {}
    identities = set()
    for name, p in model.named_parameters():
        if v11_optim.STACKED.fullmatch(name):
            is_muon = True
        elif hidden_re.fullmatch(name):
            is_muon = True
        else:
            is_muon = False
        if is_muon:
            layout = tuple(_logical_shapes_v25(model, name, p, h2))
            split = layout if p.ndim == 2 and (len(layout) != 1 or layout[0][0] != 1) else ()
            hidden.setdefault((tuple(p.shape), split), []).append(p)
            identities.add(id(p))

    _move_params(adam, identities)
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
    return [g for g in adam if g["params"]], muon


class V25HybridOptimizer:
    """Drop-in HybridOptimizer supporting both baseline BalancedNesterov and H1 CleanBalancedNesterov."""

    def __init__(self, adam, muon, dev, balanced, *, clean_sinkhorn: bool = False):
        self.adamw = torch.optim.AdamW(adam, betas=(0.9, 0.95), fused=dev.type == "cuda")
        self.muon = v11_optim.Muon(muon)
        if balanced:
            self.sinkhorn = (
                CleanBalancedNesterov(balanced) if clean_sinkhorn else v11_optim.BalancedNesterov(balanced)
            )
        else:
            self.sinkhorn = None
        self.clean_sinkhorn = clean_sinkhorn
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


def build_v25_optimizer(model, dev=None) -> V25HybridOptimizer:
    """Build exact V2.5 optimizer respecting all active G, C, H, and N flags."""
    if dev is None:
        dev = model.emb.weight.device
    flags = getattr(model, "v25_flags", frozenset())
    h1 = "h1" in flags
    h2 = "h2" in flags
    h5 = "h5" in flags

    adam, muon = _partition_v25(model, h2=h2)
    named = dict(model.named_parameters())

    def add_group(group_name: str, params: list[torch.Tensor], mult: float, wd: float):
        if not params:
            return
        ids = {id(p) for p in params}
        _move_params(adam, ids)
        adam.append(
            dict(
                group=group_name,
                params=params,
                lr=v11_optim.ADAM_PEAK * mult,
                mult=mult,
                weight_decay=wd,
            )
        )

    # G2: kshift_theta -> shift (mult=10, wd=0)
    if "g2" in flags:
        add_group("shift", [blk.kshift_theta for blk in model.layers], mult=10.0, wd=0.0)

    # C1: canon.*.weight -> canon (mult=10, wd=0)
    if "c1" in flags:
        canon_ps = [p for n, p in named.items() if ".canon." in n and n.endswith(".weight")]
        add_group("canon", canon_ps, mult=10.0, wd=0.0)

    # N1: bus_attn.bias, bus_moe.bias, mem_bus_static, mem_bus_sem -> bus_ctrl (mult=10, wd=0)
    if "n1" in flags:
        bus_ps = [
            p
            for n, p in named.items()
            if n.endswith((".bus_attn.bias", ".bus_moe.bias"))
            or n in ("mem_bus_static", "mem_bus_sem")
        ]
        add_group("bus_ctrl", bus_ps, mult=10.0, wd=0.0)

    # N5: eta1, eta2, w_match, w_sharp -> sem_ctrl (mult=10, wd=0)
    if "n5" in flags:
        sem_ctrl_ps = [
            p
            for n, p in named.items()
            if n.startswith("semantic.") and n.endswith((".eta1", ".eta2", ".w_match", ".w_sharp"))
        ]
        add_group("sem_ctrl", sem_ctrl_ps, mult=10.0, wd=0.0)

    # H5: control plane rescue (mult=8, wd=0)
    if h5:
        ctrl_ps = [p for n, p in named.items() if _is_h5_control(n)]
        add_group("control", ctrl_ps, mult=8.0, wd=0.0)

    # Sinkhorn groups (always emb.weight + memory.tables.{0,1}.weight)
    adam = [g for g in adam if g["params"]]
    tied = [model.emb.weight]
    tables = [table.weight for table in model.memory.tables]
    sink_ids = {id(p) for p in tied + tables}
    _move_params(adam, sink_ids)
    adam = [g for g in adam if g["params"]]

    if h1:
        balanced = [
            dict(
                group="tied_vocab",
                params=tied,
                mult=1.0,
                lr=v11_optim.ADAM_PEAK * 1.0,
                weight_decay=0.03,
                gamma=0.75,
                momentum=0.90,
                tau_g=1e-3,
            ),
            dict(
                group="static_engram",
                params=tables,
                mult=5.0,
                lr=v11_optim.ADAM_PEAK * 5.0,
                weight_decay=0.03,
                gamma=0.98,
                momentum=0.90,
                tau_g=1e-3,
            ),
        ]
    else:
        balanced = [
            dict(
                group="tied_vocab",
                params=tied,
                mult=1.0,
                lr=v11_optim.ADAM_PEAK * 1.0,
                weight_decay=0.0,
                gamma=v11_optim.SINK_GAMMA,
            ),
            dict(
                group="static_engram",
                params=tables,
                mult=5.0,
                lr=v11_optim.ADAM_PEAK * 5.0,
                weight_decay=0.0,
                gamma=v11_optim.SINK_GAMMA,
            ),
        ]

    opt = V25HybridOptimizer(adam, muon, dev, balanced, clean_sinkhorn=h1)

    # Exhaustive ownership verification: every parameter in exactly one group
    all_ps = list(model.parameters())
    seen = [id(p) for g in opt.param_groups for p in g["params"]]
    if len(seen) != len(all_ps) or set(seen) != {id(p) for p in all_ps}:
        raise RuntimeError(
            f"optimizer ownership mismatch: seen={len(seen)} unique={len(set(seen))} model={len(all_ps)}"
        )
    return opt


def summarize_optimizer(model, opt: V25HybridOptimizer) -> dict:
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    groups = {}
    for g in opt.param_groups:
        gn = g.get("group", "unknown")
        groups.setdefault(gn, dict(count=0, numel=0, mult=g.get("mult"), wd=g.get("weight_decay")))
        groups[gn]["count"] += len(g["params"])
        groups[gn]["numel"] += sum(p.numel() for p in g["params"])
    muon_shapes = [
        dict(shape=list(g["shape"]), split=[list(s) for s in g.get("split", ())], count=len(g["params"]))
        for g in opt.muon.param_groups
    ]
    sink_names = (
        [id_to_name[id(p)] for g in opt.sinkhorn.param_groups for p in g["params"]]
        if opt.sinkhorn is not None
        else []
    )
    return dict(
        clean_sinkhorn=opt.clean_sinkhorn,
        muon_tensors=sum(len(g["params"]) for g in opt.muon.param_groups),
        muon_shapes=muon_shapes,
        sinkhorn_tensors=sink_names,
        groups=groups,
    )
