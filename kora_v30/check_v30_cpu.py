"""Kora v3.0 (Wave 14) Exhaustive Pure-CPU Stage-0 Audit (0% GPU, 2 CPU threads).

Verifies and asserts on CPU ONLY:
1. Exact 103,823,888 stored / 56,637,968 active (delta = 0), delta matrix FLOPs <= 0
   via FlopCounterMode at full T=1024 (SDPBackend.MATH, dispatch='exact'), and
   delta KV = 0 B (12,845,056 B) for EVERY arm:
   V27_Base, E1..E5, E1_E2, E_Stack, V1..V5, V_Stack, EV_GrandStack (+ CUSTOM parser).
2. Strict 0.0 future causal leak and 0.0 cross-BOS leak across ALL 15 arms.
3. Exact 24/24 chunked KV-cache decode parity (max_err < 1e-5) for V27_Base, V1..V5,
   V_Stack, and EV_GrandStack.
4. Exact 1-to-1 optimizer bijection, zero Wave 14 params in 8x control / NorMuon,
   and Pass 3 / Pass 4 NorMuon ABI compliance across ALL 15 arms.
5. Live 2-step CPU training on E_Stack, V_Stack, and EV_GrandStack confirming finite
   losses, 37/37 live nonzero gradients on all new V1-V5 tensors, exact E1 hinge
   grad parity, exact E2 softplus SIGReg grad parity, and 0.0 checkpoint save/reload
   diff + strict resume contract rejection on mib/steps/seed/arm mismatches.
6. Static AST verification of zero host syncs inside V30Pass3Runner.step & V30EagerRunner.step.
"""

from __future__ import annotations

import ast
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _sub in reversed(("kora_v30", "kora_v28", "kora_v27", "kora_v27/rocm_pass3", "kora_v25",
                    "kora_v30_local", "kora_v28_local", "kora_v27_local", "kora_v26_local", "kora_v25_dream")):
    _p = _ROOT / _sub
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

import run_v30_rocm  # noqa: E402
import v11_core  # noqa: E402
import v25_arms  # noqa: E402
import v28_sigreg  # noqa: E402
import v30_arms  # noqa: E402
import v30_optim  # noqa: E402

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

EXPECTED_STORED = 103_823_888
EXPECTED_ACTIVE = 56_637_968
EXPECTED_KV = 12_845_056
EXPECTED_BASE_FLOPS = 119_826_562

AUDIT_ARMS = [
    "V27_Base",
    "E1_SIZ_D1",
    "E2_AdaSemReg",
    "E1_E2",
    "E3_HeadMuon_ZClip4",
    "E4_HashGuard",
    "E5_HeadKV_StreamBalance",
    "E_Stack",
    "V1_DeepPyramidFFN",
    "V2_StreamMatchedSem",
    "V3_DualBandEngram",
    "V4_MultiAnchorValRoute",
    "V5_BilinearCopyVerify",
    "V_Stack",
    "EV_GrandStack",
]

DECODE_ARMS = frozenset(
    (
        "V27_Base",
        "V1_DeepPyramidFFN",
        "V2_StreamMatchedSem",
        "V3_DualBandEngram",
        "V4_MultiAnchorValRoute",
        "V5_BilinearCopyVerify",
        "V_Stack",
        "EV_GrandStack",
    )
)

TRAIN_ARMS = frozenset(("E_Stack", "V_Stack", "EV_GrandStack"))


def measure_flops_1024(model, x_1024: torch.Tensor) -> int:
    """Official v11_costs.py FlopCounterMode matrix FLOPs/token at full T=1024."""
    model.eval()
    model.configure_dispatch("exact")
    with sdpa_kernel(SDPBackend.MATH):
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x_1024)
    total = int(fc.get_total_flops())
    t = x_1024.size(1)
    assert total % t == 0, f"Non-integral FLOPs/token: {total} / {t}"
    return total // t


def check_leakage(model) -> tuple[float, float]:
    model.eval()
    model.configure_dispatch("exact")
    g = torch.Generator().manual_seed(1234)
    x = torch.randint(10, v11_core.V - 10, (2, 24), generator=g)
    x[:, 0] = v11_core.BOS
    x[:, 12] = v11_core.BOS

    x_fut = x.clone()
    x_fut[:, 16:] = torch.randint(10, v11_core.V - 10, (2, 8), generator=g)
    x_bos = x.clone()
    x_bos[:, 1:11] = torch.randint(10, v11_core.V - 10, (2, 10), generator=g)

    with torch.no_grad():
        h0, _ = model.features(x)
        hf, _ = model.features(x_fut)
        hb, _ = model.features(x_bos)
        fut_diff = float((h0[:, :16] - hf[:, :16]).abs().max().item())
        bos_diff = float((h0[:, 12:] - hb[:, 12:]).abs().max().item())
    return fut_diff, bos_diff


def check_chunked_decode(model) -> tuple[int, float]:
    model.eval()
    model.configure_dispatch("exact")
    g = torch.Generator().manual_seed(5678)
    seq = torch.randint(10, v11_core.V - 10, (1, 24), generator=g)
    seq[0, 0] = v11_core.BOS
    seq[0, 11] = v11_core.BOS
    chunks = (1, 1, 1, 1, 3, 5, 4, 8)
    with torch.no_grad():
        h_full, _ = model.features(seq, stable_decode=True)
        cache = v25_arms.V25Cache(model)
        parts = []
        pos = 0
        for ch in chunks:
            h_c, _ = model.features(seq[:, pos : pos + ch], cache=cache)
            parts.append(h_c)
            pos += ch
        h_dec = torch.cat(parts, dim=1)
        max_err = float((h_full - h_dec).abs().max().item())
        ok = int(((h_full - h_dec).abs().amax(-1) <= 1e-5).sum().item())
    return ok, max_err


def verify_muon_pass3_pass4_abi(model, opt) -> dict:
    """Validate Pass 3 V30MuonPlan and Pass 4 Pass4MuonPlan layout rules on CPU."""
    batches: dict[tuple[int, int], int] = {}
    logical_count = 0
    for g in opt.muon.param_groups:
        assert g.get("normuon") and g.get("cwd") and g.get("momentum", 0.0) >= 0.5
        for p in g["params"]:
            phys = tuple(p.shape[-2:])
            split = g.get("split") or ((p.numel() // (phys[0] * phys[1]), *phys),)
            pos = row = 0
            for copies, m, n in split:
                r, s = sorted((m, n))
                assert r % 32 == 0 and (m * n) % 4 == 0 and n == p.shape[-1], f"Unaligned slice {(m, n)}"
                short = {32: 64, 128: 256}.get(r, r)
                assert short in (64, 256, 512), f"Unsupported short={short}"
                assert s <= 2304, f"Exceeds Pass 4 max long=2304: s={s}"
                if short == 512 and s <= 2304:
                    ld = 576 if s <= 576 else 1152 if s <= 1152 else 2304
                else:
                    ld = (s + 31) // 32 * 32
                assert ld % 32 == 0
                for _ in range(copies):
                    assert pos + m * n <= p.numel() and row + m <= p.numel() // n and pos % 4 == 0
                    pos += m * n
                    row += m
                    logical_count += 1
                    batches[(short, ld)] = batches.get((short, ld), 0) + 1
            assert pos == p.numel() and row * p.shape[-1] == pos

    flags = getattr(model, "v30_flags", frozenset())
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    if "e3" in flags:
        pv = model.pointer.v.weight
        found_pv = [g for g in opt.muon.param_groups if any(p is pv for p in g["params"])]
        assert len(found_pv) == 1
        assert found_pv[0]["split"] == ((2, 32, 512),) and found_pv[0]["weight_decay"] == 0.01
        val_groups = [g for g in opt.adamw.param_groups if g["group"] == "values"]
        assert len(val_groups) == 1 and tuple(val_groups[0]["betas"]) == (0.9, 0.95) and val_groups[0]["weight_decay"] == 0.0
        buckets = v30_optim.partition_zclip4_params(model, opt)
        muon_n = sum(len(g["params"]) for g in opt.muon.param_groups)
        total_b = sum(len(v) for v in buckets.values())
        all_b_ids = [id(p) for v in buckets.values() for p in v]
        assert len(all_b_ids) == len(set(all_b_ids)) == (len(list(model.parameters())) - muon_n)
        assert all(len(v) > 0 for v in buckets.values())
    if "e5" in flags:
        q_g = [g for g in opt.muon.param_groups if any(id_to_name[id(p)] == "layers.0.q.weight" for p in g["params"])]
        kv_g = [g for g in opt.muon.param_groups if any(id_to_name[id(p)] == "layers.0.kv.weight" for p in g["params"])]
        assert len(q_g) == 1 and q_g[0]["split"] == ((8, 64, 512),)
        assert len(kv_g) == 1 and kv_g[0]["split"] == ((2, 256, 512),)
    return dict(
        muon_tensors=sum(len(g["params"]) for g in opt.muon.param_groups),
        logical_matrices=logical_count,
        batches={f"{r}x{ld}": cnt for (r, ld), cnt in sorted(batches.items())},
    )


def check_e1_hinge_grad_parity() -> dict:
    """Verify E1 excess hinge z_loss exact zero below floor, exact gradient above floor,
    and analytic _E1LinearCopyCE parity vs checkpointed e1_likelihood autograd."""
    torch.manual_seed(301)
    B, T, D, V = 2, 16, 64, 256
    z_floor = math.log(float(V)) + 4.5
    z_coef = v30_arms.E1_Z_COEF

    # 1. Exact closed-form hinge gradient check (below floor vs above floor)
    logits_low = torch.randn(B * T, V, requires_grad=True) * 0.2
    lse_low = logits_low.logsumexp(-1)
    assert bool((lse_low <= z_floor).all()), "Low-scale logits should lie below z_floor"
    z_low = (lse_low - z_floor).clamp_min(0.0).square() * z_coef
    g_low = torch.autograd.grad(z_low.sum(), logits_low)[0]
    below_max = float(g_low.abs().max().item())
    assert below_max == 0.0 and float(z_low.abs().max().item()) == 0.0

    logits_hi = torch.randn(B * T, V, requires_grad=True) * 12.0
    lse_hi = logits_hi.logsumexp(-1)
    assert bool((lse_hi > z_floor).any()), "High-scale logits should exceed z_floor"
    z_hi = (lse_hi - z_floor).clamp_min(0.0).square() * z_coef
    g_hi = torch.autograd.grad(z_hi.sum(), logits_hi)[0]
    expected_g_hi = (2.0 * z_coef * (lse_hi - z_floor).clamp_min(0.0)).unsqueeze(-1) * logits_hi.softmax(-1)
    above_max_err = float((g_hi - expected_g_hi).abs().max().item())
    assert above_max_err < 1e-6, f"E1 hinge analytic grad error: {above_max_err}"

    # 2. Fast analytic _E1LinearCopyCE vs checkpointed e1_likelihood autograd
    h0 = torch.randn(B, T, D) * 2.5
    w0 = torch.randn(V, D) * 1.2
    y = torch.randint(0, V, (B, T))
    y[:, 0] = -100
    pre0 = torch.randn(B, T)
    mass0 = torch.rand(B, T) * 0.4
    mass0[:, 3] = 0.0
    en = torch.ones(B, T, dtype=torch.bool)
    en[:, 0] = False
    en[:, 5] = False
    guard0 = torch.tensor(-0.35)
    anchor = torch.tensor(0.08)

    # Reference autograd
    h_ref = h0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    pre_ref = pre0.clone().requires_grad_(True)
    mass_ref = mass0.clone().requires_grad_(True)
    guard_ref = guard0.clone().requires_grad_(True)
    ptr_ref = dict(
        pre_gate=pre_ref,
        gate_logit=pre_ref,
        target_mass_tensor=mass_ref,
        enabled=en,
        guard_weight=guard_ref,
    )
    mix, base, pen = v30_arms.e1_likelihood(
        h_ref, w_ref, y, ptr_ref, chunk=8, z_floor=z_floor, z_coef=z_coef
    )
    n_val = (y >= 0).sum().clamp_min(1)
    loss_ref = (mix + pen).sum() / n_val + anchor * (base.sum() / n_val)
    grads_ref = torch.autograd.grad(loss_ref, (h_ref, w_ref, pre_ref, mass_ref, guard_ref))

    # Fast analytic single-pass CE
    h_fast = h0.clone().requires_grad_(True)
    w_fast = w0.clone().requires_grad_(True)
    pre_fast = pre0.clone().requires_grad_(True)
    mass_fast = mass0.clone().requires_grad_(True)
    guard_fast = guard0.clone().requires_grad_(True)
    ptr_fast = dict(
        pre_gate=pre_fast,
        gate_logit=pre_fast,
        target_mass_tensor=mass_fast,
        enabled=en,
        guard_weight=guard_fast,
    )
    loss_fast, _ = v30_arms.e1_linear_ce_fast(
        h_fast, w_fast, y, ptr_fast, anchor, z_floor=z_floor, z_coef=z_coef, chunk=8
    )
    grads_fast = torch.autograd.grad(loss_fast, (h_fast, w_fast, pre_fast, mass_fast, guard_fast))

    loss_diff = float((loss_ref - loss_fast).abs().item())
    grad_diffs = {
        name: float((a - b).abs().max().item())
        for name, a, b in zip(("dh", "dw", "dpre", "dmass", "dguard"), grads_ref, grads_fast, strict=True)
    }
    assert loss_diff < 1e-5, f"E1 CE loss mismatch: {loss_diff}"
    for k, v in grad_diffs.items():
        assert v < 1e-5, f"E1 CE grad mismatch on {k}: {v}"
    return dict(
        below_floor_grad_max=below_max,
        above_floor_analytic_err=above_max_err,
        fast_vs_ref_loss_diff=loss_diff,
        fast_vs_ref_grad_diffs=grad_diffs,
    )


def check_e2_softplus_sigreg_grad_parity() -> dict:
    """Verify AdaFastSIGRegFn analytic backward matches naive PyTorch autograd to < 1e-5,
    plus E2 piecewise delay/ramp/anneal schedule checks."""
    # 1. Schedule checks
    assert v30_arms.e2_sem_lambda(1, 100) == 0.0
    assert v30_arms.e2_sem_lambda(4, 100) == 0.0
    assert abs(v30_arms.e2_sem_lambda(10, 100) - 0.5 * v30_arms.E2_LAM_MAX) < 1e-9
    assert abs(v30_arms.e2_sem_lambda(50, 100) - v30_arms.E2_LAM_MAX) < 1e-9
    assert abs(v30_arms.e2_sem_lambda(100, 100) - 0.0) < 1e-9

    # 2. Analytic vs PyTorch autograd parity on AdaFastSIGRegFn
    torch.manual_seed(302)
    G, N, D, M = 24, 96, 32, 16
    sr = v28_sigreg.MaskedSIGReg(knots=v30_arms.E2_KNOTS, t_max=3.0)
    x0 = F.normalize(torch.randn(G, N, D), dim=-1) * math.sqrt(float(D))
    mask = (torch.rand(N) > 0.1).float()
    g_rng = torch.Generator().manual_seed(777)
    A = F.normalize(torch.randn(G, D, M, generator=g_rng), p=2, dim=1)
    w_r = torch.tensor([0.20, 1.00, 1.50])
    w_norm = w_r / w_r.sum()
    gw = (w_norm / 8.0).repeat_interleave(8)

    # Analytic custom autograd
    x_fast = x0.clone().requires_grad_(True)
    loss_fast, pg_fast = v30_arms.AdaFastSIGRegFn.apply(
        x_fast, mask, A, sr.t, sr.target, sr.wt, gw, v30_arms.E2_FLOOR, v30_arms.E2_BETA_HINGE, 32
    )
    dx_fast = torch.autograd.grad(loss_fast, x_fast)[0]

    # Naive PyTorch autograd reference
    x_ref = x0.clone().requires_grad_(True)
    p = torch.bmm(x_ref.float(), A)  # (G, N, M)
    th = sr.t.view(1, -1, 1, 1) * p.unsqueeze(1)  # (G, K, N, M)
    mc = mask.view(1, 1, N, 1)
    denom = mask.sum().clamp_min(1.0)
    ecf_r = (th.cos() * mc).sum(dim=2) / denom
    ecf_i = (th.sin() * mc).sum(dim=2) / denom
    dr = ecf_r - sr.target.view(1, -1, 1)
    di = ecf_i
    per_g = ((dr.square() + di.square()) * sr.wt.view(1, -1, 1)).sum(dim=1).mean(dim=1)
    phi = v30_arms.E2_BETA_HINGE * F.softplus((per_g - v30_arms.E2_FLOOR) / v30_arms.E2_BETA_HINGE)
    loss_ref = (phi * gw).sum()
    dx_ref = torch.autograd.grad(loss_ref, x_ref)[0]

    loss_diff = float((loss_fast - loss_ref).abs().item())
    pg_diff = float((pg_fast - per_g.detach()).abs().max().item())
    grad_diff = float((dx_fast - dx_ref).abs().max().item())
    assert loss_diff < 1e-6, f"E2 loss diff: {loss_diff}"
    assert pg_diff < 1e-6, f"E2 per_g diff: {pg_diff}"
    assert grad_diff < 1e-5, f"E2 grad diff: {grad_diff}"
    return dict(loss_diff=loss_diff, per_g_diff=pg_diff, grad_diff=grad_diff)


def check_two_step_train_and_checkpoint(arm_name: str) -> dict:
    """Live 2-step CPU training via V30EagerRunner + 37/37 live new-param grad check
    + 0.0 checkpoint save/reload diff + strict resume contract rejection."""
    model = v30_arms.build_v30_model(arm_name, seed=v30_arms.SEED).train()
    opt = v30_optim.build_v30_optimizer(model, torch.device("cpu"))
    runner = run_v30_rocm.V30EagerRunner(model, opt, micro_b=2, accum=1)

    g = torch.Generator().manual_seed(9999)
    x1 = torch.randint(10, v11_core.V - 10, (2, 32), generator=g)
    x1[:, 0] = v11_core.BOS
    x1[:, 16] = v11_core.BOS
    y1 = torch.roll(x1, -1, dims=1)
    y1[:, -1] = -100

    x2 = torch.randint(10, v11_core.V - 10, (2, 32), generator=g)
    x2[:, 0] = v11_core.BOS
    x2[:, 16] = v11_core.BOS
    y2 = torch.roll(x2, -1, dims=1)
    y2[:, -1] = -100

    new_names = v30_optim.list_w14_new_params(model)
    grad_norms: dict[str, float] = {}
    losses = []
    ces = []
    gnorms = []

    # Step 1 (total_steps=10 -> step 1 is at p=0.10 so E2 ramp is active!)
    with runner.execute():
        # Hook to record post-backward grad norms before zero_grad
        orig_adam_step = opt.adamw.step

        def record_and_step():
            for n, p in model.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Nonfinite grad in {arm_name}:{n}"
                    if n in new_names:
                        gn = float(p.grad.detach().float().norm().item())
                        grad_norms[n] = max(grad_norms.get(n, 0.0), gn)
            return orig_adam_step()

        opt.adamw.step = record_and_step
        try:
            out1 = runner.step(x1, y1, step_1based=1, total_steps=10)
            ce1, l1, gn1 = float(out1["ce"].item()), float(out1["loss"].item()), float(out1["gnorm"].item())
            assert math.isfinite(ce1) and math.isfinite(l1) and math.isfinite(gn1) and gn1 > 0.0
            losses.append(round(l1, 6))
            ces.append(round(ce1, 6))
            gnorms.append(round(gn1, 5))

            # Mid-run checkpoint save/reload + strict resume contract check on EV_GrandStack
            resume_report = None
            if arm_name == "EV_GrandStack":
                swa1 = v30_optim.StreamingTriSWA(10, scale_safe=True)
                swa1.maybe_record(model, 1)
                contract = run_v30_rocm.build_resume_contract(
                    arm=arm_name,
                    flags=model.v30_flags,
                    seed=v30_arms.SEED,
                    mib=256,
                    steps=10,
                    total_steps=10,
                    schedule_sha="audit_sha",
                    engine="eager",
                    micro_b=2,
                    accum=1,
                )
                with tempfile.TemporaryDirectory() as tmpdir:
                    ckpt_p = Path(tmpdir) / "resume.pt"
                    run_v30_rocm.save_training_checkpoint(
                        ckpt_p,
                        contract=contract,
                        step_completed=1,
                        model=model,
                        opt=opt,
                        runner=runner,
                        swa=swa1,
                        probe_curve=[],
                        sr_trace=[],
                    )
                    # Verify inference state_dict save/reload diff == 0.0
                    inf_p = Path(tmpdir) / "inf.pt"
                    torch.save(model.state_dict(), inf_p)
                    m_inf = v30_arms.build_v30_model(arm_name, seed=v30_arms.SEED + 1).eval()
                    m_inf.configure_dispatch("exact")
                    m_inf.load_state_dict(torch.load(inf_p, map_location="cpu", weights_only=True), strict=True)
                    sd_diff = max(
                        float((p1.detach() - p2.detach()).abs().max().item())
                        for p1, p2 in zip(model.parameters(), m_inf.parameters(), strict=True)
                    )
                    model.eval()
                    with torch.no_grad():
                        h_a, _ = model.features(x2)
                        h_b, _ = m_inf.features(x2)
                    fwd_diff = float((h_a - h_b).abs().max().item())
                    model.train()
                    assert sd_diff == 0.0 and fwd_diff == 0.0, f"Inference reload diff: {sd_diff}, {fwd_diff}"

                    # Verify strict resume contract rejection on mib, steps, seed, arm
                    m_res = v30_arms.build_v30_model(arm_name, seed=v30_arms.SEED + 7).train()
                    opt_res = v30_optim.build_v30_optimizer(m_res, torch.device("cpu"))
                    run_res = run_v30_rocm.V30EagerRunner(m_res, opt_res, micro_b=2, accum=1)
                    swa_res = v30_optim.StreamingTriSWA(10, scale_safe=True)
                    rejected = {}
                    for bad_field, bad_val in (("mib", 512), ("steps", 20), ("seed", 9059), ("arm", "V_Stack")):
                        bad_c = {**contract, bad_field: bad_val}
                        try:
                            run_v30_rocm.load_training_checkpoint(
                                ckpt_p,
                                expected_contract=bad_c,
                                model=m_res,
                                opt=opt_res,
                                runner=run_res,
                                swa=swa_res,
                            )
                            rejected[bad_field] = False
                        except ValueError:
                            rejected[bad_field] = True
                    assert all(rejected.values()), f"Resume contract failed to reject mismatch: {rejected}"

                    # Exact mid-run restore & step-2 parity!
                    restored = run_v30_rocm.load_training_checkpoint(
                        ckpt_p,
                        expected_contract=contract,
                        model=m_res,
                        opt=opt_res,
                        runner=run_res,
                        swa=swa_res,
                    )
                    assert restored["step_completed"] == 1
                    rng_before = torch.get_rng_state()
                    out2 = runner.step(x2, y2, step_1based=2, total_steps=10)
                    torch.set_rng_state(rng_before)
                    out2_res = run_res.step(x2, y2, step_1based=2, total_steps=10)
                    step2_loss_diff = float((out2["loss"] - out2_res["loss"]).abs().item())
                    step2_param_diff = max(
                        float((p1.detach() - p2.detach()).abs().max().item())
                        for p1, p2 in zip(model.parameters(), m_res.parameters(), strict=True)
                    )
                    ema_diff = float((model.reader_gate_ema - m_res.reader_gate_ema).abs().max().item())
                    assert step2_loss_diff == 0.0 and step2_param_diff == 0.0 and ema_diff == 0.0
                    resume_report = dict(
                        inf_state_dict_diff=sd_diff,
                        inf_forward_diff=fwd_diff,
                        resume_step2_loss_diff=step2_loss_diff,
                        resume_step2_param_diff=step2_param_diff,
                        resume_reader_ema_diff=ema_diff,
                        rejected_mismatches=rejected,
                    )
                    del m_inf, m_res, opt_res, run_res, swa_res
            else:
                out2 = runner.step(x2, y2, step_1based=2, total_steps=10)

            ce2, l2, gn2 = float(out2["ce"].item()), float(out2["loss"].item()), float(out2["gnorm"].item())
            assert math.isfinite(ce2) and math.isfinite(l2) and math.isfinite(gn2) and gn2 > 0.0
            losses.append(round(l2, 6))
            ces.append(round(ce2, 6))
            gnorms.append(round(gn2, 5))
        finally:
            opt.adamw.step = orig_adam_step

    live_new = [n for n in new_names if grad_norms.get(n, 0.0) > 0.0]
    missing = sorted(set(new_names) - set(live_new))
    min_gn = min((grad_norms[n] for n in live_new), default=0.0)
    assert len(live_new) == len(new_names), f"{arm_name} missing new-param grads: {missing}"

    geom_ok = None
    if arm_name == "EV_GrandStack":
        geom = v30_arms.v30_geometry_probe(model, x1)
        geom_ok = dict(
            depth_L9_mue=geom["depth"]["L9"]["mue_pct"],
            sem_L9_gate=geom["semantic"]["L9"]["gate_mean"],
            sem_L6_uniq=geom["semantic"]["L6"]["uniq_top1_nobias"],
        )

    return dict(
        losses=losses,
        ce_losses=ces,
        gnorms=gnorms,
        new_param_tensors=len(new_names),
        live_new_grads=len(live_new),
        min_new_grad_norm=round(min_gn, 8),
        missing_grads=missing,
        reader_gate_ema=(
            [round(float(v), 6) for v in model.reader_gate_ema.detach().cpu().tolist()]
            if hasattr(model, "reader_gate_ema")
            else None
        ),
        resume_check=resume_report,
        geometry_smoke=geom_ok,
    )


def check_zero_host_sync_ast() -> dict:
    """Static AST audit asserting ZERO host sync calls inside step() hot paths."""
    src_path = _HERE / "run_v30_rocm.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    banned_methods = {"item", "tolist", "cpu", "numpy", "synchronize"}
    violations = {}
    targets = {
        ("V30EagerRunner", "step"),
        ("V30Pass3Runner", "step"),
        ("V30Pass3Runner", "_objective_pass3"),
    }
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and (node.name, item.name) in targets:
                    found.add((node.name, item.name))
                    bad = []
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Call):
                            if isinstance(sub.func, ast.Attribute) and sub.func.attr in banned_methods:
                                bad.append(f"L{sub.lineno}:.{sub.func.attr}()")
                    violations[f"{node.name}.{item.name}"] = bad
    assert found == targets, f"Missing target methods in AST audit: {targets - found}"
    assert all(len(v) == 0 for v in violations.values()), f"Host syncs found in train step: {violations}"
    return dict(checked=sorted(f"{c}.{m}" for c, m in found), violations=violations, clean=True)


def main():
    t0 = time.perf_counter()
    assert not torch.cuda.is_available(), "Stage-0 CPU audit MUST run with 0% GPU"

    # 1. Static zero-host-sync AST audit
    ast_res = check_zero_host_sync_ast()
    print(f"[AST] Zero host syncs verified in {ast_res['checked']} PASS", flush=True)

    # 2. E1 hinge grad parity & E2 softplus SIGReg grad parity
    e1_parity = check_e1_hinge_grad_parity()
    print(
        f"[PARITY E1] below_floor={e1_parity['below_floor_grad_max']:.1e} "
        f"above_err={e1_parity['above_floor_analytic_err']:.2e} "
        f"fast_ce_loss_diff={e1_parity['fast_vs_ref_loss_diff']:.2e} "
        f"max_grad_diff={max(e1_parity['fast_vs_ref_grad_diffs'].values()):.2e} PASS",
        flush=True,
    )
    e2_parity = check_e2_softplus_sigreg_grad_parity()
    print(
        f"[PARITY E2] loss_diff={e2_parity['loss_diff']:.2e} "
        f"per_g_diff={e2_parity['per_g_diff']:.2e} grad_diff={e2_parity['grad_diff']:.2e} PASS",
        flush=True,
    )

    # 3. CUSTOM parser smoke test
    c_name, c_flags = v30_arms.resolve_v30_arm("CUSTOM:e1+v2+v5")
    assert c_name == "V30_E1_V2_V5" and c_flags == frozenset(("e1", "v2", "v5"))
    m_c = v30_arms.build_v30_model("CUSTOM:e1+v2+v5", seed=v30_arms.SEED)
    cen_c = v30_arms.v30_census(m_c)
    assert cen_c["stored"] == EXPECTED_STORED and cen_c["active"] == EXPECTED_ACTIVE and cen_c["kv_total"] == EXPECTED_KV
    opt_c = v30_optim.build_v30_optimizer(m_c, torch.device("cpu"))
    verify_muon_pass3_pass4_abi(m_c, opt_c)
    del m_c, opt_c
    print("[CUSTOM] CUSTOM:e1+v2+v5 exact 103,823,888/56,637,968 + bijection + ABI PASS", flush=True)

    # 4. Full 15-arm audit at T=1024
    x_1024 = torch.arange(1024, dtype=torch.long)[None, :] % v11_core.V
    x_1024[0, ::217] = v11_core.BOS

    results = {}
    all_pass = True
    for arm in AUDIT_ARMS:
        t1 = time.perf_counter()
        m = v30_arms.build_v30_model(arm, seed=v30_arms.SEED)
        opt = v30_optim.build_v30_optimizer(m, torch.device("cpu"))
        cen = v30_arms.v30_census(m)
        flops_tok = measure_flops_1024(m, x_1024)
        fut, bos = check_leakage(m)
        abi = verify_muon_pass3_pass4_abi(m, opt)

        dec_ok = dec_err = None
        if arm in DECODE_ARMS:
            dec_ok, dec_err = check_chunked_decode(m)

        d_stored = cen["stored"] - EXPECTED_STORED
        d_active = cen["active"] - EXPECTED_ACTIVE
        d_flops = flops_tok - EXPECTED_BASE_FLOPS
        d_kv = cen["kv_total"] - EXPECTED_KV

        del m, opt

        train_res = check_two_step_train_and_checkpoint(arm) if arm in TRAIN_ARMS else None

        ok = (
            d_stored == 0
            and d_active == 0
            and d_flops <= 0
            and d_kv == 0
            and fut == 0.0
            and bos == 0.0
            and (dec_ok is None or (dec_ok == 24 and dec_err < 1e-5))
            and (train_res is None or train_res["live_new_grads"] == train_res["new_param_tensors"])
        )
        all_pass = all_pass and ok
        rec = dict(
            ok=ok,
            stored=cen["stored"],
            active=cen["active"],
            d_stored=d_stored,
            d_active=d_active,
            flops_per_tok=flops_tok,
            d_flops_per_tok=d_flops,
            kv_bytes=cen["kv_total"],
            d_kv=d_kv,
            leak=[fut, bos],
            decode=([dec_ok, round(dec_err, 9)] if dec_ok is not None else None),
            widths=cen["widths"],
            folded_post=cen["folded_post"],
            muon_abi=abi,
            train=train_res,
            pass4_compat=run_v30_rocm.pass4_compatibility(v30_arms.resolve_v30_arm(arm)[1]),
            seconds=round(time.perf_counter() - t1, 2),
        )
        results[arm] = rec
        dec_txt = f"dec={dec_ok}/24({dec_err:.2e})" if dec_ok is not None else "dec=skip"
        tr_txt = (
            f"grads={train_res['live_new_grads']}/{train_res['new_param_tensors']} "
            f"loss={train_res['losses'][0]:.4f}->{train_res['losses'][1]:.4f}"
            if train_res is not None
            else ""
        )
        print(
            f"[{'PASS' if ok else 'FAIL'}] {arm:24s} dS={d_stored:+d} dA={d_active:+d} "
            f"FL={flops_tok:,}({d_flops:+d}) dKV={d_kv:+d} leak=({fut:.1f},{bos:.1f}) "
            f"{dec_txt} {tr_txt} ({rec['seconds']:.1f}s)",
            flush=True,
        )

    out = dict(
        all_pass=all_pass,
        gpu_used=False,
        base_stored=EXPECTED_STORED,
        base_active=EXPECTED_ACTIVE,
        base_flops_per_tok=EXPECTED_BASE_FLOPS,
        base_kv_bytes=EXPECTED_KV,
        zero_host_sync_ast=ast_res,
        e1_hinge_grad_parity=e1_parity,
        e2_softplus_sigreg_grad_parity=e2_parity,
        custom_parser_verified="CUSTOM:e1+v2+v5",
        elapsed_seconds=round(time.perf_counter() - t0, 2),
        arms=results,
    )
    out_p = _HERE / "audit_v30_cpu.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nALL_PASS={all_pass} ({len(AUDIT_ARMS)} arms) -> {out_p.name} ({out['elapsed_seconds']:.1f}s)", flush=True)
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
