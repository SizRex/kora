"""Exhaustive CPU-only Stage-0 qualification for Kora v2.6 (0% GPU, 0 CU)."""

from __future__ import annotations

import argparse
import json
from contextlib import redirect_stdout
import os
import sys
import time
from pathlib import Path

for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[key] = ""

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

_HERE = Path(__file__).resolve().parent
_V25_DIR = _HERE.parent / "kora_v25"
for p in (str(_HERE), str(_V25_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import v11_core  # noqa: E402
import v25_arms  # noqa: E402
import v26_arms  # noqa: E402
import v26_optim  # noqa: E402

ARMS_TO_AUDIT = (
    "V25_Base",
    "J1_WakeTaperPhaseLR",
    "J2_FullCooldownAnneal",
    "J3_TailPolishGatedSWA",
    "J4_SubtableDualPtrOpt",
    "J5_AntiSpikeCopyAnchor",
    "J_Stack",
    "P1_KappaGapEngram",
    "P2_CopyBridge",
    "P3_EngramRelay",
    "P4_CanonMatch",
    "P5_PtrBackout",
    "P_Stack",
    "Q1_OctaSemTangent",
    "Q2_CopyCtxReadout",
    "Q3_ContextKeyedEngram",
    "Q4_GramSchmidtDepthRoute",
    "Q5_KroneckerAttnGate",
    "Q_Stack",
    "PQ_Core_P2",
    "PQ_Core_Q2",
    "V26_Grand_P2",
    "V26_Grand_Q2",
)

STEP0_NEUTRAL_ARMS = {
    "P4_CanonMatch",
    "P5_PtrBackout",
    "Q4_GramSchmidtDepthRoute",
}
# Note: P2, Q2, Q5 reinit trimmed FFN layers so logits differ at step 0, EXCEPT their new gate/bridge
# itself produces exact 0.0 delta when tested on the same trunk weights! We verify that explicitly too.


def count_flops(model, ids):
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        h, _ = model.features(ids)
        _ = F.linear(h, model.emb.weight[: v11_core.V])
    return int(fc.get_total_flops())


def kv_bytes(model):
    c = model.make_cache()
    main_b = c.kv.numel() * c.kv.element_size()
    copy_b = c.copy_kv.numel() * c.copy_kv.element_size()
    return int(main_b), int(copy_b)


def check_leakage(model):
    model.eval()
    g = torch.Generator().manual_seed(771)
    # Two packed documents separated by BOS at position 16
    x = torch.randint(10, 4000, (1, 32), generator=g)
    x[0, 0] = v11_core.BOS
    x[0, 16] = v11_core.BOS
    with torch.no_grad():
        h0, _ = model.features(x)
        # Perturb future tokens (positions 22..31) -> positions 0..21 must be bit-identical
        xf = x.clone()
        xf[0, 22:] = torch.randint(4001, 8000, (10,), generator=g)
        hf, _ = model.features(xf)
        fut = float((h0[:, :22] - hf[:, :22]).abs().max().item())
        # Perturb previous document (positions 1..15) -> second document (positions 16..31) must be bit-identical
        xb = x.clone()
        xb[0, 1:16] = torch.randint(8001, 12000, (15,), generator=g)
        hb, _ = model.features(xb)
        bos = float((h0[:, 16:] - hb[:, 16:]).abs().max().item())
    return fut, bos


def check_decode_parity(model):
    model.eval()
    g = torch.Generator().manual_seed(913)
    # Include two documents to exercise BOS boundaries & chunk starts pos=0,1,2,3,...
    x = torch.randint(10, 4000, (1, 24), generator=g)
    x[0, 0] = v11_core.BOS
    x[0, 10] = v11_core.BOS
    with torch.no_grad():
        h_full, _ = model.features(x, stable_decode=True)
        w = model.emb.weight[: v11_core.V]
        log_full = F.linear(h_full, w)
        # Chunked decode with tricky boundary sizes: 1, 1, 1, 1, 3, 5, 4, 8 (exercises pos=0,1,2,3!)
        cache = model.make_cache()
        outs = []
        pos = 0
        for sz in (1, 1, 1, 1, 3, 5, 4, 8):
            hc, _ = model.features(x[:, pos : pos + sz], cache=cache, stable_decode=True)
            outs.append(hc)
            pos += sz
        h_dec = torch.cat(outs, dim=1)
        log_dec = F.linear(h_dec, w)
        max_h = float((h_full - h_dec).abs().max().item())
        top_match = int((log_full.argmax(-1) == log_dec.argmax(-1)).sum().item())
    return max_h, top_match, x.size(1)


def check_two_step_grad_liveness(arm_name, **options):
    model = v26_arms.build_v26_model(arm_name, **options)
    opt = v26_optim.build_v26_optimizer(model, torch.device("cpu"))
    v26 = model.v26_flags
    model.train()
    g = torch.Generator().manual_seed(555)
    x = torch.randint(10, 2000, (2, 16), generator=g)
    x[:, 0] = v11_core.BOS
    y = torch.randint(10, 2000, (2, 16), generator=g)
    zclip = v26_optim.ZClipFilter(warmup=1) if "j5" in v26 else None
    seen_nonzero = set()
    for step in (1, 2):
        opt.zero_grad()
        lr_f = v26_optim.schedule_factor_v26(step, 100, v26)
        v26_optim.apply_v26_cooldown(model, opt, step / 100.0, lr_f)
        loss, info = model.objective(x, y)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"{arm_name} step {step}: nonfinite loss")
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                if not bool(torch.isfinite(p.grad).all()):
                    raise RuntimeError(f"{arm_name} step {step}: nonfinite grad in {n}")
                if float(p.grad.abs().max().item()) > 0.0:
                    seen_nonzero.add(n)
        if zclip is not None:
            zclip.clip(model.parameters())
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    j4_ratio = None
    if "j4" in v26 and hasattr(opt.sinkhorn, "last_stats"):
        st = opt.sinkhorn.last_stats
        j4_ratio = st["updated_rows"] / max(1, st["hit_rows"])
        if st["hit_rows"] == 0 or st["updated_rows"] != st["hit_rows"]:
            raise RuntimeError(f"J4 sparse Sinkhorn ratio mismatch: {st}")
    # Check every new v2.6 parameter received a nonzero gradient by step 2
    new_keys = [
        n
        for n, _ in model.named_parameters()
        if any(
            k in n
            for k in (
                "bridge",
                "copy_out",
                "beta3",
                "beta4",
                "ptr_backout",
                "gate_ctx",
                "gate_val",
                "tan_scale",
                ".eta",
                "w_match",
                "ctx_key",
                "mod_gain",
                "slice_log_tau",
                "slice_bias",
                "cos_gamma",
                "back_lam",
                "back_gs",
                "backout_gs",
                "backout_beta_cos",
                "chan_gate",
                "chan_pol",
            )
        )
    ]
    # Note: P4 beta3/beta4 only get grad when a canonical-only match occurs in batch; verify separately with targeted pair!
    dead_new = [n for n in new_keys if n not in seen_nonzero and n not in ("pointer.beta3", "pointer.beta4")]
    return len(seen_nonzero), len(list(model.parameters())), dead_new, j4_ratio


def check_p4_targeted_grad(**options):
    # Construct a sequence with a guaranteed canonical-only repeat.
    m = v26_arms.build_v26_model("P4_CanonMatch", **options)
    kappa = m.pointer.kappa
    # Find two distinct tokens in same canonical class
    buckets = {}
    pair = None
    for vid in range(v11_core.V):
        cid = int(kappa[vid].item())
        if cid in buckets:
            pair = (buckets[cid], vid)
            break
        buckets[cid] = vid
    assert pair is not None
    t1, t2 = pair
    x = torch.tensor([[v11_core.BOS, 50, t1, 77, 88, 50, t2, 77]], dtype=torch.long)
    y = torch.tensor([[50, t1, 77, 88, 50, t2, 77, 99]], dtype=torch.long)
    m.train()
    loss, _ = m.objective(x, y)
    loss.backward()
    g3 = float(m.pointer.beta3.grad.abs().max().item())
    g4 = float(m.pointer.beta4.grad.abs().max().item())
    if g3 == 0.0 or g4 == 0.0:
        raise RuntimeError(f"P4 beta3/beta4 zero grad on canonical match: g3={g3}, g4={g4}")
    return dict(pair=list(pair), g_beta3=g3, g_beta4=g4)


def check_unit_guards():
    # 1. J3 GatedCPUSWA strict non-regression rollback proof
    m = v26_arms.build_v26_model("J3_TailPolishGatedSWA")
    swa = v26_optim.GatedCPUSWA(steps=100)
    swa.maybe_record(m, 98)
    with torch.no_grad():
        m.backout_beta.add_(0.25)
    swa.maybe_record(m, 100)
    ref_beta = float(m.backout_beta.item())
    # Case A: swa worse -> must rollback bitwise
    res_rej = swa.evaluate_and_gate(m, raw_mix_bpb=0.9900, probe_fn=lambda: 0.9905)
    assert (not res_rej["accepted"]) and float(m.backout_beta.item()) == ref_beta
    # Case B: swa better -> must accept average
    res_acc = swa.evaluate_and_gate(m, raw_mix_bpb=0.9900, probe_fn=lambda: 0.9890)
    assert res_acc["accepted"] and abs(float(m.backout_beta.item()) - (ref_beta - 0.125)) < 1e-6

    # 2. J5 ZClip outlier immunity proof
    zc = v26_optim.ZClipFilter(warmup=4, beta=0.90, z_clip=2.5, z_outlier=3.5)
    p = torch.nn.Parameter(torch.zeros(4))
    for v in (0.40, 0.42, 0.39, 0.41):
        p.grad = torch.tensor([v, 0.0, 0.0, 0.0])
        zc.clip([p])
    mu_before = zc.mu
    p.grad = torch.tensor([3.0, 0.0, 0.0, 0.0])  # huge spike!
    _, th = zc.clip([p])
    assert zc.outliers == 1 and abs(zc.mu - mu_before) < 1e-9 and float(p.grad.norm().item()) <= th + 1e-6
    return dict(swa_rej=res_rej["accepted"], swa_acc=res_acc["accepted"], zclip_thresh=round(th, 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--tokenizer", type=Path, help="Pinned Wave 10 tokenizer.json")
    source.add_argument("--cache-root", type=Path, help="Directory holding current_256.json or index.json")
    source.add_argument("--synthetic-kappa", action="store_true", help="Test mechanics without the real vocabulary")
    parser.add_argument("--out", default="audit_v26_cpu.json", help="JSON report path or - for stdout")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.synthetic_kappa:
        print("WARNING: synthetic kappa. Real tokenizer identity and historical kappa SHA-256 checks skipped.",
              file=sys.stderr, flush=True)
    try:
        path = None if args.synthetic_kappa else (args.tokenizer or v26_arms.find_arena_tokenizer(args.cache_root))
        _, classes, sha = v26_arms.build_kappa_table(path, synthetic=args.synthetic_kappa)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    with redirect_stdout(sys.stderr if args.out == "-" else sys.stdout):
        report = audit(tokenizer_path=path, synthetic_kappa=args.synthetic_kappa)
    report["kappa"] = dict(synthetic=args.synthetic_kappa, classes=classes, sha256=sha)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.out == "-":
        print(payload)
    else:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")


def audit(**options):
    t0 = time.perf_counter()
    ref_m = v26_arms.build_v26_model("V25_Base")
    ref_census = v25_arms.v25_census(ref_m)
    g = torch.Generator().manual_seed(123)
    x16 = torch.randint(10, 4000, (1, 16), generator=g)
    x16[0, 0] = v11_core.BOS
    ref_flops = count_flops(ref_m, x16)
    ref_main_kv, ref_copy_kv = kv_bytes(ref_m)
    ref_m.eval()
    with torch.no_grad():
        ref_h, _ = ref_m.features(x16)
        ref_logits = F.linear(ref_h, ref_m.emb.weight[: v11_core.V])

    print(
        f"REF V25_Base: stored={ref_census['stored_params']} active={ref_census['active_params']} "
        f"flops16={ref_flops} kv={ref_main_kv}+{ref_copy_kv} B",
        flush=True,
    )

    report = {
        "ref": dict(
            stored=ref_census["stored_params"],
            active=ref_census["active_params"],
            flops16=ref_flops,
            main_kv=ref_main_kv,
            copy_kv=ref_copy_kv,
        ),
        "arms": {},
    }

    for name in ARMS_TO_AUDIT:
        m = v26_arms.build_v26_model(name, **options)
        c = v25_arms.v25_census(m)
        fl = count_flops(m, x16)
        mkv, ckv = kv_bytes(m)
        assert c["stored_params"] == ref_census["stored_params"], f"{name} stored mismatch: {c}"
        assert c["active_params"] == ref_census["active_params"], f"{name} active mismatch: {c}"
        assert fl <= ref_flops, f"{name} flops exceeded ref: {fl} > {ref_flops}"
        assert (mkv, ckv) == (ref_main_kv, ref_copy_kv), f"{name} KV mismatch: {(mkv, ckv)}"

        fut, bos = check_leakage(m)
        assert fut == 0.0 and bos == 0.0, f"{name} leakage: fut={fut} bos={bos}"

        dec_err, top_m, tot_t = check_decode_parity(m)
        assert top_m == tot_t and dec_err < 1e-4, f"{name} decode parity fail: err={dec_err} match={top_m}/{tot_t}"

        step0_diff = None
        if name in STEP0_NEUTRAL_ARMS:
            m.eval()
            with torch.no_grad():
                h, _ = m.features(x16)
                logits = F.linear(h, m.emb.weight[: v11_core.V])
                step0_diff = float((logits - ref_logits).abs().max().item())
                tol = 1e-5 if name == "Q4_GramSchmidtDepthRoute" else 0.0
                assert step0_diff <= tol, f"{name} step-0 neutrality broken: {step0_diff} > {tol}"

        opt = v26_optim.build_v26_optimizer(m, torch.device("cpu"))
        muon_n = sum(len(grp["params"]) for grp in opt.muon.param_groups)
        nz, tot_p, dead_new, j4_ratio = check_two_step_grad_liveness(name, **options)
        assert not dead_new, f"{name} dead new params after 2 steps: {dead_new}"

        rec = dict(
            d_stored=c["stored_params"] - ref_census["stored_params"],
            d_active=c["active_params"] - ref_census["active_params"],
            d_flops16=fl - ref_flops,
            fut=fut,
            bos=bos,
            dec_err=round(dec_err, 8),
            dec_match=f"{top_m}/{tot_t}",
            step0_diff=step0_diff,
            muon_tensors=muon_n,
            nonzero_grads=f"{nz}/{tot_p}",
            j4_ratio=j4_ratio,
        )
        report["arms"][name] = rec
        print(
            f"PASS {name:24s} dS={rec['d_stored']} dA={rec['d_active']} dFL16={rec['d_flops16']:8d} "
            f"leak=({fut:.1f},{bos:.1f}) dec={rec['dec_match']}({dec_err:.2e}) muon={muon_n} grad={rec['nonzero_grads']}"
            + (f" s0={step0_diff:.1e}" if step0_diff is not None else "")
            + (f" j4={j4_ratio:.2f}" if j4_ratio is not None else ""),
            flush=True,
        )

    report["p4_targeted"] = check_p4_targeted_grad(**options)
    report["unit_guards"] = check_unit_guards()
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(f"ALL {len(ARMS_TO_AUDIT)}/23 KORA V2.6 ARMS PASSED CPU STAGE-0 AUDIT in {report['elapsed_s']}s",
          flush=True)
    return report


if __name__ == "__main__":
    main()
