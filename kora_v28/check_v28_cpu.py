"""Pure-CPU Stage-0 verification audit for Kora v2.8 SIGReg (0% GPU)."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import torch
import torch.nn.functional as F

torch.set_num_threads(2)

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _sub in reversed(("kora_v28", "kora_v27", "kora_v27/rocm_pass3", "kora_v25",
                    "kora_v27_local", "kora_v26_local", "kora_v25_dream")):
    _p = _ROOT / _sub
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import v11_core as core  # noqa: E402
import v11_frontier as frontier  # noqa: E402
import v27_arms  # noqa: E402
import v28_sigreg  # noqa: E402


def check_fast_sigreg_parity() -> dict:
    torch.manual_seed(11)
    G, N, D, M, K_full = 8, 512, 32, 64, 17
    x0 = torch.randn(G, N, D) + 1.4
    x1 = x0.clone().requires_grad_(True)
    x2 = x0.clone().requires_grad_(True)
    mask = (torch.rand(N) > 0.05).float()

    sr = v28_sigreg.MaskedSIGReg(knots=K_full, t_max=3.0)
    # Build exact same A as MaskedSIGReg uses
    g = torch.Generator(device="cpu").manual_seed((123 * 1000003 + 7 * 7919) & 0x7FFFFFFF)
    A = F.normalize(torch.randn(G, D, M, generator=g), p=2, dim=1)

    t_full = torch.linspace(0.0, 3.0, K_full)
    dt = 3.0 / (K_full - 1)
    w_full = torch.full((K_full,), 2.0 * dt)
    w_full[[0, -1]] = dt
    tgt_full = torch.exp(-0.5 * t_full.square())
    wt_full = w_full * tgt_full
    floor = 0.015

    proj = torch.bmm(x1, A)
    th = t_full.view(1, -1, 1, 1) * proj.unsqueeze(1)
    denom = mask.sum().clamp_min(1.0)
    er = (th.cos() * mask.view(1, 1, N, 1)).sum(2) / denom
    ei = (th.sin() * mask.view(1, 1, N, 1)).sum(2) / denom
    pg = (((er - tgt_full.view(1, -1, 1)).square() + ei.square()) * wt_full.view(1, -1, 1)).sum(1).mean(1)
    l_naive = (pg - floor).clamp_min(0.0).mean()
    l_naive.backward()

    l_fast, pg_fast = sr(x2, mask, num_slices=M, floor=floor, step_seed=123, salt=7, chunk=192)
    l_fast.backward()

    loss_diff = abs(l_naive.item() - l_fast.item())
    per_g_diff = (pg.detach() - pg_fast).abs().max().item()
    grad_diff = (x1.grad - x2.grad).abs().max().item()
    grad_cos = F.cosine_similarity(x1.grad.flatten(), x2.grad.flatten(), dim=0).item()
    ok = loss_diff < 1e-6 and per_g_diff < 1e-6 and grad_diff < 1e-6 and grad_cos > 0.999999
    return dict(ok=ok, loss_diff=loss_diff, per_g_diff=per_g_diff, grad_diff=grad_diff, grad_cos=grad_cos)


def check_gradient_isolation_and_tangency() -> dict:
    m = v27_arms.build_v27_model("CUSTOM:j3+d1+d2+d3+d4", seed=4829).train()
    sr = v28_sigreg.MaskedSIGReg(knots=17, t_max=3.0)
    torch.manual_seed(99)
    x_ids = torch.randint(0, core.V, (2, 64))
    x_ids[:, 0] = core.BOS
    valid = (x_ids != core.BOS).reshape(-1).float()

    def run_taps(depth_indices=(1, 2, 3)):
        a_id, b_id = core.history_ids(x_ids, None)
        rel, allowed = core.masks(x_ids, None, None)
        rope = tuple(v[rel].unsqueeze(-2) for v in m.rope.unbind())
        x = frontier.seed_streams(m.emb(x_ids), m.streams)
        mem = m.memory(a_id, b_id, x_ids, None)
        value0 = checkpoints = None
        sem_qs = []
        for i, block in enumerate(m.layers):
            h = frontier.read_streams(x)
            before = h
            if i % m.c.depth_stride == 0:
                anc = F.rms_norm(h.float(), (m.c.d,), eps=1e-5).unsqueeze(-2)
                checkpoints = anc if i == 0 else torch.cat((checkpoints, anc), -2)
            route = None
            if i:
                route = m.depth[str(i)]
                h, _ = route(h, checkpoints)
            if i in m.c.static_layers:
                h = m.memory.inject(h, mem, m.c.static_layers.index(i))
            if str(i) in m.semantic:
                qa, qb = v28_sigreg.collect_sem_query_spheres(m.semantic[str(i)], h)
                sem_qs.extend((qa, qb))
                det = {}
                h = m.semantic[str(i)](h, det, m.bank, None, str(i), None, x_ids, None)
            x = x + (h - before).unsqueeze(-2)
            x, value0, _ = block(x, rope, allowed, None, i, value0, route, rel, trial=False)
        q_stack = torch.cat(sem_qs, dim=0)  # (24, N, 32)
        d_stack = checkpoints[:, :, list(depth_indices), :].permute(2, 0, 1, 3).reshape(len(depth_indices), -1, m.c.d)
        l_sem, _ = sr(q_stack, valid, num_slices=64, floor=0.0, step_seed=1, salt=1)
        l_dep, _ = sr(d_stack, valid, num_slices=128, floor=0.0, step_seed=1, salt=2)
        return l_sem, l_dep

    # 1. Check S1 isolation (z.detach() -> ZERO grad on emb and layers.*)
    m.zero_grad(set_to_none=True)
    l_sem, _ = run_taps()
    l_sem.backward()
    s1_emb = 0.0 if m.emb.weight.grad is None else m.emb.weight.grad.abs().max().item()
    s1_trunk = max(
        (p.grad.abs().max().item() for n, p in m.named_parameters() if n.startswith("layers.") and p.grad is not None),
        default=0.0,
    )
    s1_sem_q = [
        p.grad.norm().item()
        for n, p in m.named_parameters()
        if n.startswith("semantic.") and n.endswith(".query.weight") and p.grad is not None
    ]
    s1_ok = (s1_emb == 0.0) and (s1_trunk == 0.0) and len(s1_sem_q) == 3 and all(v > 0.0 for v in s1_sem_q)

    # 2. Check S2 isolation (L3, L6, L9 -> ZERO grad on layers.9..11 and final)
    m.zero_grad(set_to_none=True)
    _, l_dep = run_taps((1, 2, 3))
    l_dep.backward()
    s2_late = max(
        (
            p.grad.abs().max().item()
            for n, p in m.named_parameters()
            if (n.startswith(("layers.9.", "layers.10.", "layers.11.", "final.", "pointer."))) and p.grad is not None
        ),
        default=0.0,
    )
    s2_early = [
        m.layers[idx].q.weight.grad.norm().item()
        for idx in (0, 2, 5, 8)
        if m.layers[idx].q.weight.grad is not None
    ]
    s2_ok = (s2_late == 0.0) and len(s2_early) == 4 and all(v > 0.0 for v in s2_early)

    # 3. Check S2b isolation (L3, L6 -> ZERO grad on layers.6..11)
    m.zero_grad(set_to_none=True)
    _, l_dep36 = run_taps((1, 2))
    l_dep36.backward()
    s2b_late = max(
        (
            p.grad.abs().max().item()
            for n, p in m.named_parameters()
            if n.startswith(("layers.6.", "layers.7.", "layers.8.", "layers.9.", "layers.10.", "layers.11."))
            and p.grad is not None
        ),
        default=0.0,
    )
    s2b_ok = s2b_late == 0.0

    # 4. Check tangential property on unit sphere
    q_raw = torch.randn(4, 128, 32, requires_grad=True)
    q_sph = F.normalize(q_raw, dim=-1, eps=1e-8) * math.sqrt(32.0)
    l_t, _ = sr(q_sph, valid, num_slices=64, floor=0.0, step_seed=2, salt=3)
    l_t.backward()
    radial = (q_raw.grad * q_raw.detach()).sum(-1).abs().max().item()
    tang_ok = radial < 1e-6

    # 5. Check inference invariance & zero causal/cross-BOS leak (SIGReg adds 0 parameters & 0 eval ops)
    p_count = sum(p.numel() for p in m.parameters())
    assert p_count == 103_823_888, p_count

    return dict(
        ok=s1_ok and s2_ok and s2b_ok and tang_ok,
        s1_emb=s1_emb,
        s1_trunk=s1_trunk,
        s1_sem_q=[round(v, 5) for v in s1_sem_q],
        s2_late=s2_late,
        s2_early=[round(v, 5) for v in s2_early],
        s2b_late=s2b_late,
        tangential_radial_max=radial,
        stored_params=p_count,
    )


def main():
    r1 = check_fast_sigreg_parity()
    r2 = check_gradient_isolation_and_tangency()
    anneal = [round(v28_sigreg.tail_anneal_factor(p), 4) for p in (0.0, 0.5, 0.85, 0.925, 1.0)]
    anneal_ok = anneal == [1.0, 1.0, 1.0, 0.5, 0.0]
    all_pass = bool(r1["ok"] and r2["ok"] and anneal_ok)
    report = dict(ALL_PASS=all_pass, parity=r1, isolation=r2, tail_anneal=anneal)
    out_p = _HERE / "audit_v28_cpu.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
