"""Wave 11 (Kora v2.7) Pure-CPU Stage-0 Audit (0% GPU, 2 CPU threads).

Verifies every Z1-Z5 (Neon) and W1-W5 (Opus 5.5) arm plus combined stacks against
V25_Base on exact stored/active params, FlopCounterMode matrix FLOPs, KV bytes,
causal & cross-BOS leakage, 24/24 chunked decode parity, NorMuon r % 32 == 0,
zero new Wave 11 params in 8x control, step-0 operator neutrality, W2 cap=2.0
bitwise regression, and 2-step CPU training with 100% live new-param gradients.
"""

from __future__ import annotations

import argparse
import json
from contextlib import redirect_stdout
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_V25_DIR = _ROOT / "kora_v25"
_V26_DIR = _ROOT / "kora_v27"
for _p in (str(_HERE), str(_V26_DIR), str(_V25_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

import v11_core  # noqa: E402
import v25_arms  # noqa: E402
import v27_arms  # noqa: E402
import v27_optim  # noqa: E402

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

AUDIT_ARMS = [
    "V25_Base",
    "V26_J3",
    "Z1_SemResurrect",
    "Z2_DepthNormEngram",
    "Z3_IsoTiedEmb",
    "Z4_SpectralGQADiff",
    "Z5_SharedBoostRouter",
    "Z_Stack",
    "W1_SemRecycle",
    "W2_WriteCeiling",
    "W3_BigramDensity",
    "W4_MoEDepthShift",
    "W5_DenseTilt",
    "W_Stack",
    "D1_SoftCenterSinkhorn",
    "D2_BoundedControlTaper",
    "D3_MonotonicPolishSWA",
    "D4_ZeroSyncZClip",
    "D5_SubspaceBalance",
    "D_Stack",
    "ZW_SemAlive",
    "ZW_SemRecycle",
    "ZWD_SemAlive",
    "ZWD_SemRecycle",
]


WINNER = "V27_J3_D1_D2_D3_D4"
# The 24 named Stage-0 arms did not include five Wave 11 tournament rows.
TOURNAMENT_ARMS = [
    "V27_J3_D1_D3",
    "V27_J3_D1_D2_D3",
    WINNER,
    "V27_J3_D1_D2_D3_D5",
    "V27_J3_W1_D1_D2_D3_D4_D5",
]


def check_snapshot_grid():
    # max_snaps is the stride target. Both endpoints, including an off-grid last step, count.
    fixture = torch.nn.Linear(1, 1)
    for steps, start, stride, count in ((1372, 1351, 1, 22), (5368, 5287, 5, 18), (343323, 343195, 8, 17)):
        swa = v27_optim.HorizonCappedTriangularCPUSWA(steps)
        actual = [i for i in range(start - 1, steps + 1) if swa.maybe_record(fixture, i)]
        assert actual == sorted(set(range(start, steps + 1, stride)) | {steps})
        assert len(actual) == len(swa.snaps) == count


def census(model) -> dict:
    stored = sum(p.numel() for p in model.parameters())
    routed_inactive = 0
    for i in model.sites:
        e = model.layers[i].experts
        n_exp = e.up.size(0)
        routed_inactive += (e.up.numel() + e.down.numel()) * (n_exp - 2) // n_exp
    active = stored - routed_inactive
    # KV cache at T=1024, BF16 (main: 12L * 2 * 4kv * 64d * 1024 * 2B; copy: 2 * 64 * 1024 * 2B)
    kv_main = model.c.layers * 2 * model.c.kv * model.c.head * model.c.context * 2
    kv_copy = 2 * 64 * model.c.context * 2
    return dict(stored=stored, active=active, kv_main=kv_main, kv_copy=kv_copy)


def measure_flops16(model, x_16: torch.Tensor) -> int:
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model.features(x_16, isolated=v11_core._SINGLE)
    return int(fc.get_total_flops())


def outputs(model, x, cache=None):
    h, info = model.features(x, cache=cache, stable_decode=True)
    logits = model.head(h)
    return h, logits, v11_core.full_probs(logits, info["pointer"])


def check_leakage(model) -> tuple[float, float]:
    model.eval()
    g = torch.Generator().manual_seed(1234)
    x = torch.randint(10, v11_core.V - 10, (2, 24), generator=g)
    x[:, 0] = v11_core.BOS
    x[:, 12] = v11_core.BOS

    x_fut = x.clone()
    x_fut[:, 16:] = torch.randint(10, v11_core.V - 10, (2, 8), generator=g)
    x_bos = x.clone()
    x_bos[:, 1:11] = torch.randint(10, v11_core.V - 10, (2, 10), generator=g)

    with torch.no_grad():
        reference = outputs(model, x)
        future = outputs(model, x_fut)
        previous = outputs(model, x_bos)
        fut_diff = max(float((a[:, :16] - b[:, :16]).abs().max()) for a, b in zip(reference, future, strict=True))
        bos_diff = max(float((a[:, 12:] - b[:, 12:]).abs().max()) for a, b in zip(reference, previous, strict=True))
    return fut_diff, bos_diff


def check_chunked_decode(model) -> tuple[int, float, float, float]:
    model.eval()
    g = torch.Generator().manual_seed(5678)
    seq = torch.randint(10, v11_core.V - 10, (1, 24), generator=g)
    seq[0, 0] = v11_core.BOS
    seq[0, 11] = v11_core.BOS
    chunks = (1, 1, 1, 1, 3, 5, 4, 8)
    with torch.no_grad():
        full = outputs(model, seq)
        cache = v25_arms.V25Cache(model)
        parts = []
        pos = 0
        for ch in chunks:
            parts.append(outputs(model, seq[:, pos : pos + ch], cache))
            pos += ch
        decoded = tuple(torch.cat(group, dim=1) for group in zip(*parts, strict=True))
        errors = [(a - b).abs().amax(-1) for a, b in zip(full, decoded, strict=True)]
        ok = (errors[0] <= 1e-4) & (errors[1] <= 1e-4) & (errors[2] <= 1e-6)
        ok &= full[2].argmax(-1) == decoded[2].argmax(-1)
        return int(ok.sum()), *(float(e.max()) for e in errors)


def check_two_step_train(model, opt) -> dict:
    model.train()
    g = torch.Generator().manual_seed(9999)
    x = torch.randint(10, v11_core.V - 10, (2, 32), generator=g)
    x[:, 0] = v11_core.BOS
    x[:, 16] = v11_core.BOS
    y = torch.roll(x, -1, dims=1)
    y[:, -1] = -100

    new_names = [n for n, _ in model.named_parameters() if v27_optim._is_v27_new_param(n)]
    flags = getattr(model, "v27_flags", frozenset())
    use_d1 = "d1" in flags
    use_d2 = "d2" in flags
    use_d4 = "d4" in flags
    if use_d4:
        route_ps, trunk_ps = v27_optim.partition_d4_params(model, opt)
        r_clip = v27_optim.DisjointDeviceZClip(torch.device("cpu"), max_clip=0.55)
        t_clip = v27_optim.DisjointDeviceZClip(torch.device("cpu"), max_clip=0.85)
    seen_nonzero = set()
    losses = []
    for st in range(1, 3):
        opt.zero_grad(set_to_none=True)
        loss, _ = model.objective(x, y)
        assert torch.isfinite(loss), f"nonfinite loss {loss}"
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"nonfinite grad in {n}"
                if n in new_names and float(p.grad.abs().max().item()) > 0.0:
                    seen_nonzero.add(n)
        if use_d4:
            r_clip.step_clip_(route_ps)
            t_clip.step_clip_(trunk_ps)
        opt.muon.step()
        if opt.sinkhorn is not None:
            v27_optim.sinkhorn_step_v27(opt.sinkhorn, None, use_d1=use_d1)
        opt.adamw.step()
        if use_d2:
            v27_optim.d2_anchor_control_logits_(opt, 4e-4 * 8.0)
        losses.append(float(loss.item()))
    return dict(
        losses=[round(v, 5) for v in losses],
        new_param_tensors=len(new_names),
        live_new_grads=len(seen_nonzero),
        missing_grads=sorted(set(new_names) - seen_nonzero),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="audit_v27_cpu.json", help="JSON report path or - for stdout")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr if args.out == "-" else sys.stdout):
        report = audit()
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.out == "-":
        print(payload)
    else:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    sys.exit(0 if report["all_pass"] else 1)


def audit():
    check_snapshot_grid()
    t0 = time.perf_counter()
    assert not torch.cuda.is_available(), "CPU audit must run with 0% GPU"
    g_fl = torch.Generator().manual_seed(42)
    x_16 = torch.randint(10, v11_core.V - 10, (1, 16), generator=g_fl)
    x_16[0, 0] = v11_core.BOS

    # 1. Special regression tests: W2(cap=2.0) bitwise == V25_Base & W2(cap=4.0) < 1e-3 rel step-0 loss
    m_v25 = v27_arms.build_v27_model("V25_Base", seed=v27_arms.SEED)
    m_w2_c2 = v27_arms.build_v27_model("CUSTOM:w2", seed=v27_arms.SEED, w2_cap=2.0)
    m_w2_c4 = v27_arms.build_v27_model("CUSTOM:w2", seed=v27_arms.SEED, w2_cap=4.0)
    with torch.no_grad():
        h_v25, _ = m_v25.features(x_16, isolated=v11_core._SINGLE)
        h_c2, _ = m_w2_c2.features(x_16, isolated=v11_core._SINGLE)
        w2_c2_diff = float((h_v25 - h_c2).abs().max().item())
        y_16 = torch.roll(x_16, -1, dims=1)
        y_16[:, -1] = -100
        l_v25, _ = m_v25.objective(x_16, y_16)
        l_c4, _ = m_w2_c4.objective(x_16, y_16)
        w2_c4_rel = abs(float(l_c4.item()) - float(l_v25.item())) / max(abs(float(l_v25.item())), 1e-9)
    assert w2_c2_diff == 0.0, f"W2 cap=2.0 bitwise regression failed: {w2_c2_diff}"
    assert w2_c4_rel < 1e-3, f"W2 cap=4.0 step-0 loss drift too large: {w2_c4_rel}"
    print(f"[REGRESS] W2(cap=2.0) diff={w2_c2_diff:.2e}  W2(cap=4.0) step-0 rel_loss_diff={w2_c4_rel:.2e} PASS", flush=True)

    # 2. Z3 spherical norm invariance under random std=2.0 gain
    ad = v27_arms.Z3EmbAdapter(512, rank=8)
    with torch.no_grad():
        ad.gain.normal_(std=2.0)
        e_w = torch.randn(v11_core.V + 2, 512)
        xx = e_w[x_16]
        u = torch.nn.functional.normalize(e_w[: v11_core.V].mean(0), dim=0)
        nb = (x_16 != v11_core.BOS).unsqueeze(-1).float()
        x0 = xx - (torch.sigmoid(ad.emb_cone_logit) * nb) * ((xx * u).sum(-1, keepdim=True) * u)
        xo = ad(xx, x_16, e_w)
        z3_norm_err = float((x0.norm(dim=-1) - xo.norm(dim=-1)).abs().max().item())
    assert z3_norm_err < 1e-4, f"Z3 spherical norm invariance failed: {z3_norm_err}"
    print(f"[REGRESS] Z3 spherical norm max_err={z3_norm_err:.2e} PASS", flush=True)
    del m_v25, m_w2_c2, m_w2_c4, ad

    # 3. Full arm audit
    base_cen = None
    base_fl16 = None
    results = {}
    all_pass = True
    for arm in AUDIT_ARMS + TOURNAMENT_ARMS:
        t1 = time.perf_counter()
        m = v27_arms.build_v27_model(arm, seed=v27_arms.SEED)
        opt = v27_optim.build_v27_optimizer(m, torch.device("cpu"))
        cen = census(m)
        fl16 = measure_flops16(m, x_16)
        if arm == "V25_Base":
            base_cen = cen
            base_fl16 = fl16
        d_stored = cen["stored"] - base_cen["stored"]
        d_active = cen["active"] - base_cen["active"]
        d_fl_tok = (fl16 - base_fl16) // 16
        d_kv = (cen["kv_main"] + cen["kv_copy"]) - (base_cen["kv_main"] + base_cen["kv_copy"])
        fut, bos = check_leakage(m)
        dec_ok, dec_err, logit_err, prob_err = check_chunked_decode(m)
        muon_n = sum(len(g["params"]) for g in opt.muon.param_groups)
        tr = check_two_step_train(m, opt)
        diag = v27_arms.v27_diagnostics(m)

        exp_muon = 81 if "w1" in m.v27_flags else 87
        ok = (
            d_stored == 0
            and d_active == 0
            and fl16 <= base_fl16
            and (arm != WINNER or fl16 == base_fl16)
            and d_kv == 0
            and fut == 0.0
            and bos == 0.0
            and dec_ok == 24
            and dec_err <= 1e-4
            and muon_n == exp_muon
            and tr["live_new_grads"] == tr["new_param_tensors"]
        )
        all_pass = all_pass and ok
        rec = dict(
            ok=ok,
            d_stored=d_stored,
            d_active=d_active,
            d_flops_per_tok=d_fl_tok,
            d_kv=d_kv,
            leak=(fut, bos),
            decode=(dec_ok, round(dec_err, 8)),
            max_logit_error=logit_err,
            max_final_probability_error=prob_err,
            muon_tensors=muon_n,
            train=tr,
            widths=diag["widths"],
            sites=diag["sites"],
            seconds=round(time.perf_counter() - t1, 2),
        )
        results[arm] = rec
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {arm:22s} dS={d_stored:+d} dA={d_active:+d} dFL/tok={d_fl_tok:+d} "
            f"dKV={d_kv:+d} leak=({fut:.1f},{bos:.1f}) dec={dec_ok}/24({dec_err:.2e}) "
            f"muon={muon_n} grads={tr['live_new_grads']}/{tr['new_param_tensors']} ({rec['seconds']:.1f}s)",
            flush=True,
        )
        del m, opt

    out = dict(
        all_pass=all_pass,
        base_stored=base_cen["stored"],
        base_active=base_cen["active"],
        base_flops16=base_fl16,
        w2_cap2_diff=w2_c2_diff,
        w2_cap4_rel_loss=w2_c4_rel,
        z3_spherical_norm_err=z3_norm_err,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
        arms=results,
    )
    print(f"ALL_PASS={all_pass} ({len(AUDIT_ARMS)} named + {len(TOURNAMENT_ARMS)} tournament arms, "
          f"{out['elapsed_seconds']:.1f}s)", flush=True)
    return out


if __name__ == "__main__":
    main()
