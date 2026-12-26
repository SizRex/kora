"""Kora v2.8 (Wave 12): Hinged, Tangential, Zero-Sync MaskedSIGReg for DepthRoute & SharedSemBank.

Strictly zero inference cost (+0 params, +0 FLOPs, +0 KV bytes, 0 ops in eval/inference).
Designed from live CPU checkpoint forensics of Kora v2.7 (V27_J3_D1_D2_D3_D4, 0.97862 Mix BPB).
"""

from __future__ import annotations

import dataclasses
import math
import torch
import torch.nn.functional as F


@dataclasses.dataclass(frozen=True)
class SIGRegSpec:
    name: str
    lam_sem: float = 0.0
    floor_sem: float = 0.015
    slices_sem: int = 64
    lam_depth: float = 0.0
    floor_depth: float = 0.010
    slices_depth: int = 128
    depth_indices: tuple[int, ...] = (1, 2, 3)  # Bank indices: 0=L0, 1=L3, 2=L6, 3=L9
    anneal_start: float = 0.85
    knots: int = 9  # 8 positive knots on (0, 3.0], C^inf Gaussian integrand exact to <1e-4
    t_max: float = 3.0
    subsample_stride: int = 6  # 6144 -> 1024 tokens/microbatch (2048/step), 12x faster, floor ~0.001 << 0.010
    sem_chunk: int = 1024
    depth_chunk: int = 1024


V28_SPECS: dict[str, SIGRegSpec] = {
    "SR0_Base": SIGRegSpec("SR0_Base"),
    "SR1_Sem": SIGRegSpec("SR1_Sem", lam_sem=0.010, floor_sem=0.015, slices_sem=64),
    "SR2_Depth": SIGRegSpec(
        "SR2_Depth", lam_depth=0.025, floor_depth=0.010, slices_depth=128, depth_indices=(1, 2, 3)
    ),
    "SR2b_DepthL36": SIGRegSpec(
        "SR2b_DepthL36", lam_depth=0.025, floor_depth=0.010, slices_depth=128, depth_indices=(1, 2)
    ),
    "SR3_Joint": SIGRegSpec(
        "SR3_Joint",
        lam_sem=0.010,
        floor_sem=0.015,
        slices_sem=64,
        lam_depth=0.025,
        floor_depth=0.010,
        slices_depth=128,
        depth_indices=(1, 2, 3),
    ),
    "SR3b_JointL36": SIGRegSpec(
        "SR3b_JointL36",
        lam_sem=0.010,
        floor_sem=0.015,
        slices_sem=64,
        lam_depth=0.025,
        floor_depth=0.010,
        slices_depth=128,
        depth_indices=(1, 2),
    ),
}


def resolve_v28_arm(token: str) -> SIGRegSpec:
    if token in V28_SPECS:
        return V28_SPECS[token]
    raise ValueError(f"unknown Kora v2.8 SIGReg arm: {token!r}; valid={sorted(V28_SPECS)}")


def tail_anneal_factor(progress: float, start: float = 0.85) -> float:
    """1.0 over [0, start], smooth cosine decay to 0.0 over [start, 1.0]."""
    if progress <= start:
        return 1.0
    u = min(1.0, (progress - start) / max(1e-6, 1.0 - start))
    return 0.5 * (1.0 + math.cos(math.pi * u))


class FastSIGRegFn(torch.autograd.Function):
    """Chunked, zero-(G,K,N,M)-saved, analytic-backward Epps-Pulley SIGReg with per-group hinge.

    Vectorizes over all K=16 positive knots inside each N-chunk so kernel launch count is tiny
    (<=6 chunks at B6x1024) while peak scratch stays ~50-100 MiB and saved VRAM is O(G*K*M) (<100 KiB).
    Zero host synchronizations (.item() never called).
    """

    @staticmethod
    def forward(ctx, x, mask, A, t, target, wt, floor: float, chunk: int):
        # x: (G, N, D), mask: (N,), A: (G, D, M), t/target/wt: (K,) for k=1..K
        G, N, D = x.shape
        M = A.size(-1)
        K = t.size(0)
        m = mask.float()
        denom = m.sum().clamp_min(1.0)
        t_view = t.view(1, K, 1, 1)

        ecf_r = x.new_zeros((G, K, M), dtype=torch.float32)
        ecf_i = x.new_zeros((G, K, M), dtype=torch.float32)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            p = torch.bmm(x[:, s:e, :].float(), A)  # (G, C, M)
            mc = m[s:e].view(1, 1, e - s, 1)
            th = t_view * p.unsqueeze(1)  # (G, K, C, M)
            ecf_r.add_((th.cos() * mc).sum(dim=2))
            ecf_i.add_((th.sin() * mc).sum(dim=2))

        ecf_r.div_(denom)
        ecf_i.div_(denom)
        dr = ecf_r - target.view(1, K, 1)
        di = ecf_i
        per_g = ((dr.square() + di.square()) * wt.view(1, K, 1)).sum(dim=1).mean(dim=1)  # (G,)
        active = (per_g > floor).float()
        loss = (per_g - floor).clamp_min(0.0).mean()
        ctx.save_for_backward(x, m, A, t, wt, dr, di, active, denom)
        ctx.chunk = chunk
        return loss, per_g.detach()

    @staticmethod
    def backward(ctx, grad_loss, _):
        x, m, A, t, wt, dr, di, active, denom = ctx.saved_tensors
        G, N, D = x.shape
        M = A.size(-1)
        K = t.size(0)
        chunk = ctx.chunk
        t_view = t.view(1, K, 1, 1)

        scale = (grad_loss.float() * (2.0 / (G * M)) / denom) * active  # (G,)
        w_t = (wt * t).view(1, K, 1)
        coeff_r = (dr * w_t * scale.view(G, 1, 1)).unsqueeze(2)  # (G, K, 1, M)
        coeff_i = (di * w_t * scale.view(G, 1, 1)).unsqueeze(2)  # (G, K, 1, M)

        dx = torch.empty_like(x)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            p = torch.bmm(x[:, s:e, :].float(), A)  # (G, C, M)
            th = t_view * p.unsqueeze(1)  # (G, K, C, M)
            dp = (coeff_i * th.cos() - coeff_r * th.sin()).sum(dim=1)  # (G, C, M)
            dp.mul_(m[s:e].view(1, e - s, 1))
            dx[:, s:e, :] = torch.bmm(dp, A.mT).to(x.dtype)
        return dx, None, None, None, None, None, None, None


class MaskedSIGReg(torch.nn.Module):
    """Stateless-parameter (0 learnable params) Epps-Pulley SIGReg module."""

    def __init__(self, knots: int = 17, t_max: float = 3.0):
        super().__init__()
        t_full = torch.linspace(0.0, t_max, knots, dtype=torch.float32)
        dt = t_max / (knots - 1)
        w_full = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        w_full[[0, -1]] = dt
        target_full = torch.exp(-0.5 * t_full.square())
        # Skip k=0 (t=0 -> cos=1, sin=0 -> identically zero contribution)
        self.register_buffer("t", t_full[1:].contiguous(), persistent=False)
        self.register_buffer("target", target_full[1:].contiguous(), persistent=False)
        self.register_buffer("wt", (w_full * target_full)[1:].contiguous(), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        num_slices: int,
        floor: float,
        step_seed: int,
        salt: int,
        chunk: int = 1024,
        stride: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if stride > 1 and x.size(1) >= stride * 64:
            off = (step_seed * 131 + salt * 17) % stride
            x = x[:, off::stride, :].contiguous()
            valid_mask = valid_mask[off::stride].contiguous()
        G, N, D = x.shape
        g = torch.Generator(device=x.device).manual_seed((step_seed * 1000003 + salt * 7919) & 0x7FFFFFFF)
        A = torch.randn(G, D, num_slices, generator=g, device=x.device, dtype=torch.float32)
        A = F.normalize(A, p=2, dim=1)
        return FastSIGRegFn.apply(x, valid_mask, A, self.t, self.target, self.wt, float(floor), int(chunk))


def collect_sem_query_spheres(reader, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract detached-input per-head scaled unit-sphere queries (sqrt(d_k)*a, sqrt(d_k)*b).

    Gradients flow ONLY into reader.query.weight (0.0 gradient into trunk h / reader.pre),
    and are strictly tangential to S^{d_k-1} (zero norm conflict with H2 NorMuon).
    """
    c = reader.c
    z_det = reader.pre(h.float()).detach()
    q = reader.query(z_det).reshape(-1, c.sem_heads, 2, c.sem_key).transpose(0, 1)  # (H, N, 2, d_k)
    a, b = F.normalize(q, dim=-1, eps=1.0e-8).unbind(2)  # each (H, N, d_k)
    scale = math.sqrt(float(c.sem_key))
    return a * scale, b * scale


@torch.no_grad()
def sigreg_geometry_probe(model, x_ids: torch.Tensor, *, core_mod, frontier_mod) -> dict:
    """Fast deterministic geometry audit of DepthRoute & SharedSemBank on a real validation batch."""
    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device
    x_ids = x_ids.to(dev)
    c = model.c
    sr = MaskedSIGReg(knots=17, t_max=3.0).to(dev)
    valid = (x_ids != core_mod.BOS).reshape(-1).float()

    a_id, b_id = core_mod.history_ids(x_ids, None)
    rel, allowed = core_mod.masks(x_ids, None, None)
    rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
    x = frontier_mod.seed_streams(model.emb(x_ids), model.streams)
    mem = model.memory(a_id, b_id, x_ids, None)

    anchors = {}
    sem_report = {}
    value0 = checkpoints = None

    for i, block in enumerate(model.layers):
        h = frontier_mod.read_streams(x)
        before = h
        if i % c.depth_stride == 0:
            anc = F.rms_norm(h.float(), (c.d,), eps=1e-5).unsqueeze(-2)
            anchors[f"L{i}"] = anc.squeeze(-2).reshape(-1, c.d).clone()
            checkpoints = anc if i == 0 else torch.cat((checkpoints, anc), -2)
        route = None
        if i:
            route = model.depth[str(i)]
            h, _ = route(h, checkpoints)
        if i in c.static_layers:
            h = model.memory.inject(h, mem, c.static_layers.index(i))
        if str(i) in model.semantic:
            rd = model.semantic[str(i)]
            z = rd.pre(h.float())
            q = rd.query(z).reshape(-1, c.sem_heads, 2, c.sem_key).transpose(0, 1)
            qa, qb = F.normalize(q, dim=-1, eps=1e-8).unbind(2)
            tau = rd.log_tau.clamp(math.log(2.0), math.log(32.0)).exp()[:, None, None]
            left = torch.bmm(qa, F.normalize(model.bank.k1, dim=-1).mT) * tau
            top1_nobias = left.argmax(-1)
            top1_bias = (left + rd.b1[:, None]).argmax(-1)
            agree = float((top1_nobias == top1_bias).float().mean().item())
            uniq_nb = float(sum(len(top1_nobias[hh].unique()) for hh in range(c.sem_heads)) / c.sem_heads)

            scale = math.sqrt(float(c.sem_key))
            q_spheres = torch.cat((qa * scale, qb * scale), dim=0)  # (8, N, 32)
            _, sr_heads = sr(q_spheres, valid, num_slices=64, floor=0.0, step_seed=777, salt=i + 1)

            # Per-head raw PR and mean energy on qa
            pr_list, mue_list = [], []
            for hh in range(c.sem_heads):
                u = qa[hh] * scale  # (N, 32)
                mu = u.mean(0)
                mue = float((mu.square().sum() / u.square().mean(0).sum().clamp_min(1e-12)).item())
                sv = torch.linalg.svdvals(u.cpu())
                ev = sv.square()
                pr = float((ev.sum().square() / ev.square().sum().clamp_min(1e-12)).item())
                pr_list.append(round(pr, 2))
                mue_list.append(round(100.0 * mue, 1))

            det = {}
            h = rd(h, det, model.bank, None, str(i), None, x_ids, None)
            gate = det["gate"].float()
            sem_report[f"L{i}"] = dict(
                head_sr_mean=round(float(sr_heads.mean().item()), 4),
                head_sr_max=round(float(sr_heads.max().item()), 4),
                head_pr_raw=pr_list,
                head_mue_pct=mue_list,
                score_tok_std=round(float(left.std(dim=1).mean().item()), 4),
                bias_b1_std=round(float(rd.b1.std().item()), 4),
                bias_b1_max=round(float(rd.b1.abs().max().item()), 3),
                top1_agree_pct=round(100.0 * agree, 1),
                uniq_top1_nobias=round(uniq_nb, 1),
                gate_mean=round(float(gate.mean().item()), 5),
                gate_p99=round(float(gate.quantile(0.99).item()), 4),
                gate_max=round(float(gate.max().item()), 4),
                gate_gt05_pct=round(100.0 * float((gate > 0.05).float().mean().item()), 2),
            )
        x = x + (h - before).unsqueeze(-2)
        x, value0, _ = block(x, rope, allowed, None, i, value0, route, rel, trial=False)

    depth_report = {}
    for k in ("L0", "L3", "L6", "L9"):
        a_t = anchors[k]  # (N, 512)
        _, sr_a = sr(a_t.unsqueeze(0), valid, num_slices=128, floor=0.0, step_seed=777, salt=100 + int(k[1:]))
        mu = a_t.mean(0)
        mue = float((mu.square().sum() / a_t.square().mean(0).sum().clamp_min(1e-12)).item())
        sv = torch.linalg.svdvals(a_t.cpu())
        ev = sv.square()
        pr = float((ev.sum().square() / ev.square().sum().clamp_min(1e-12)).item())
        depth_report[k] = dict(
            sigreg=round(float(sr_a.item()), 4),
            mue_pct=round(100.0 * mue, 1),
            pr_raw=round(pr, 1),
        )

    def cos_pair(k1, k2):
        u1 = F.normalize(anchors[k1], dim=-1)
        u2 = F.normalize(anchors[k2], dim=-1)
        return round(float((u1 * u2).sum(-1).mean().item()), 4)

    cross_cos = {
        "L0_L3": cos_pair("L0", "L3"),
        "L3_L6": cos_pair("L3", "L6"),
        "L3_L9": cos_pair("L3", "L9"),
        "L6_L9": cos_pair("L6", "L9"),
    }

    if was_train:
        model.train()
    return dict(depth=depth_report, cross_cos=cross_cos, semantic=sem_report)
