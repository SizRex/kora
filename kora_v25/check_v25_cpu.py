"""Strict 0% GPU CPU Qualification Suite for the Kora v2.5 Unified Dream Portfolio.

Verifies all 24 named arms + custom dynamic stacks (G1-G5, C1, H1-H5, N1-N5,
synergy pairs, and grand stacks) plus 8 deep mechanistic proofs without touching
any GPU or spending any cloud CU.
"""

from __future__ import annotations

import argparse
import gc
from contextlib import redirect_stdout
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

torch.set_num_threads(2)

import v11_bayes_guard
import v11_core
import v11_data
import v11_models
import v11_optim
import v11_semantic
import v25_arms
import v25_optim
import v25_pilot

EXPECTED_STORED = 103_823_888
EXPECTED_ACTIVE = 56_637_968


def exact_flops_1x16(model) -> int:
    model.eval()
    for blk in model.layers:
        if blk.experts is not None:
            blk.experts.path = "exact"
    x = torch.randint(0, v11_core.V, (1, 16), dtype=torch.long, generator=torch.Generator().manual_seed(99))
    x[:, 0] = v11_core.BOS
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        h, _ = model.features(x)
        _ = model.head(h)
    return int(fc.get_total_flops())


def audit_leakage(model) -> dict:
    model.eval()
    for blk in model.layers:
        if blk.experts is not None:
            blk.experts.path = "exact"
    g = torch.Generator().manual_seed(1234)
    x1 = torch.randint(0, v11_core.V, (2, 64), generator=g)
    x1[:, 0] = v11_core.BOS
    x1[:, 32] = v11_core.BOS
    x2 = x1.clone()
    x2[:, 40:] = torch.randint(0, v11_core.V, (2, 24), generator=g)
    x3 = x1.clone()
    x3[:, 1:32] = torch.randint(0, v11_core.V, (2, 31), generator=g)
    with torch.no_grad():
        h1, i1 = model.features(x1)
        l1 = model.head(h1).float()
        lp1 = v11_core.full_probs(l1, i1["pointer"]).clamp_min(1e-30).log()
        h2, i2 = model.features(x2)
        l2 = model.head(h2).float()
        lp2 = v11_core.full_probs(l2, i2["pointer"]).clamp_min(1e-30).log()
        h3, i3 = model.features(x3)
        l3 = model.head(h3).float()
        lp3 = v11_core.full_probs(l3, i3["pointer"]).clamp_min(1e-30).log()

        fut = [
            float((l1[:, :40] - l2[:, :40]).abs().max()),
            float((lp1[:, :40] - lp2[:, :40]).abs().max()),
            float((h1[:, :40] - h2[:, :40]).abs().max()),
        ]
        bos = [
            float((l1[:, 32:] - l3[:, 32:]).abs().max()),
            float((lp1[:, 32:] - lp3[:, 32:]).abs().max()),
            float((h1[:, 32:] - h3[:, 32:]).abs().max()),
        ]
        for s in model.sites:
            k = str(s)
            fut.append(float((i1["moe"][k]["ids"][:, :40] - i2["moe"][k]["ids"][:, :40]).abs().max()))
            fut.append(float((i1["moe"][k]["probs"][:, :40] - i2["moe"][k]["probs"][:, :40]).abs().max()))
            bos.append(float((i1["moe"][k]["ids"][:, 32:] - i3["moe"][k]["ids"][:, 32:]).abs().max()))
            bos.append(float((i1["moe"][k]["probs"][:, 32:] - i3["moe"][k]["probs"][:, 32:]).abs().max()))
        for r in model.c.readers:
            k = str(r)
            fut.append(float((i1["semantic"][k]["slots"][:, :40] - i2["semantic"][k]["slots"][:, :40]).abs().max()))
            bos.append(float((i1["semantic"][k]["slots"][:, 32:] - i3["semantic"][k]["slots"][:, 32:]).abs().max()))

        xm1 = torch.randint(0, v11_core.V, (2, 32), generator=g)
        xm2 = xm1.clone()
        xm2[:, 1:] = torch.randint(0, v11_core.V, (2, 31), generator=g)
        hm1, _ = model.features(xm1)
        hm2, _ = model.features(xm2)
        mid = float((hm1[:, :1] - hm2[:, :1]).abs().max())

    return dict(future_max_abs=max(fut), cross_bos_max_abs=max(bos), mid_doc_col0_max_abs=mid)


def _is_new_param(name: str, flags: frozenset[str]) -> bool:
    if "g2" in flags and "kshift_theta" in name:
        return True
    if "g3" in flags and name.startswith("backout_"):
        return True
    if "g4" in flags and name.startswith("semantic.11."):
        return True
    if "g1" in flags and "experts.router" in name:
        return True
    if "n1" in flags and (".bus_attn." in name or ".bus_moe." in name or name.startswith("mem_bus_")):
        return True
    if "n2" in flags and name.startswith("memory.tables."):
        return True
    if "n3" in flags and name.endswith(".odds_theta"):
        return True
    if "n4" in flags and any(
        t in name for t in ("head_ctrl", "w_sharp", "u_cmp", "self_bias_1", "qn_w", "kn_w")
    ):
        return True
    if "n5" in flags and any(
        name.endswith(s) for s in (".u2", ".eta1", ".eta2", ".w_match", ".w_sharp", ".mod_a.weight", ".mod_b.weight")
    ):
        return True
    return False


def proof_a_h1_clean_sinkhorn() -> dict:
    """Proof A: 12-step sparse packed replay proving H1 cures Engram ghost rows & vocab RMS overshoot."""
    g = torch.Generator().manual_seed(2026)
    n_bi, n_voc, d_e, d_v = 4096, 2048, 64, 128
    w_bi_base = torch.randn(n_bi, d_e, generator=g) * 0.02
    w_bi_h1 = w_bi_base.clone()
    w_voc_base = torch.randn(n_voc, d_v, generator=g) * 0.02
    w_voc_h1 = w_voc_base.clone()
    w_voc_adam = w_voc_base.clone()

    for t in (w_bi_base, w_bi_h1, w_voc_base, w_voc_h1, w_voc_adam):
        t.requires_grad_(True)

    opt_base = v11_optim.BalancedNesterov([
        dict(group="tied_vocab", params=[w_voc_base], lr=4e-4, mult=1.0, weight_decay=0.0, gamma=0.98),
        dict(group="static_engram", params=[w_bi_base], lr=2e-3, mult=5.0, weight_decay=0.0, gamma=0.98),
    ])
    opt_h1 = v25_optim.CleanBalancedNesterov([
        dict(group="tied_vocab", params=[w_voc_h1], lr=4e-4, mult=1.0, weight_decay=0.03, gamma=0.75, momentum=0.90),
        dict(group="static_engram", params=[w_bi_h1], lr=2e-3, mult=5.0, weight_decay=0.03, gamma=0.98, momentum=0.90),
    ])
    opt_adam = torch.optim.AdamW([w_voc_adam], lr=4e-4, betas=(0.9, 0.95), weight_decay=0.0)

    step12 = {}
    # Persistent signal direction + per-step mini-batch noise (matches real correlated token gradients)
    voc_signal = torch.randn(n_voc, d_v, generator=g) * 0.03
    for step in range(1, 13):
        # Sparse Engram gradient: ~350 unique buckets hit per step (just like real packed batches)
        hits = torch.randint(0, n_bi, (350,), generator=g)
        g_bi = torch.zeros(n_bi, d_e)
        g_bi[hits] = torch.randn(len(hits), d_e, generator=g) * 0.05
        # Realistic Zipfian softmax vocab gradient: frequent tokens hit every step + sparse rare tokens + tiny background
        v_freq = torch.arange(0, 256)
        v_rare = torch.randint(256, n_voc, (160,), generator=g)
        v_hits = torch.cat((v_freq, v_rare))
        g_voc = torch.randn(n_voc, d_v, generator=g) * 1e-5
        g_voc[v_hits] = voc_signal[v_hits] + torch.randn(len(v_hits), d_v, generator=g) * 0.02

        prev_bi_base = w_bi_base.detach().clone()
        prev_bi_h1 = w_bi_h1.detach().clone()
        prev_voc_base = w_voc_base.detach().clone()
        prev_voc_h1 = w_voc_h1.detach().clone()
        prev_voc_adam = w_voc_adam.detach().clone()

        w_bi_base.grad = g_bi.clone()
        w_bi_h1.grad = g_bi.clone()
        w_voc_base.grad = g_voc.clone()
        w_voc_h1.grad = g_voc.clone()
        w_voc_adam.grad = g_voc.clone()

        opt_base.step()
        opt_h1.step()
        opt_adam.step()

        if step == 12:
            nz_bi = int((g_bi.norm(dim=1) > 0).sum().item())
            upd_base = int(((w_bi_base.detach() - prev_bi_base).norm(dim=1) > 0).sum().item())
            upd_h1 = int(((w_bi_h1.detach() - prev_bi_h1).norm(dim=1) > 0).sum().item())
            rms_adam = float((w_voc_adam.detach()[v_freq] - prev_voc_adam[v_freq]).square().mean().sqrt())
            rms_base = float((w_voc_base.detach()[v_freq] - prev_voc_base[v_freq]).square().mean().sqrt())
            rms_h1 = float((w_voc_h1.detach()[v_freq] - prev_voc_h1[v_freq]).square().mean().sqrt())
            step12 = dict(
                engram_nonzero_grad_rows=nz_bi,
                engram_updated_rows_base=upd_base,
                engram_updated_rows_h1=upd_h1,
                engram_ghost_ratio_base=round(upd_base / max(1, nz_bi), 4),
                engram_ghost_ratio_h1=round(upd_h1 / max(1, nz_bi), 4),
                vocab_rms_ratio_base_vs_adam=round(rms_base / max(1e-12, rms_adam), 4),
                vocab_rms_ratio_h1_vs_adam=round(rms_h1 / max(1e-12, rms_adam), 4),
            )

    assert step12["engram_ghost_ratio_base"] > 3.0, f"expected baseline ghost explosion: {step12}"
    assert step12["engram_ghost_ratio_h1"] == 1.0, f"H1 must eliminate all ghost rows: {step12}"
    assert step12["vocab_rms_ratio_h1_vs_adam"] < step12["vocab_rms_ratio_base_vs_adam"], step12
    assert 0.85 <= step12["vocab_rms_ratio_h1_vs_adam"] <= 1.25, step12
    return step12


def proof_b_h3_reg_anneal() -> dict:
    """Proof B: H3_RegAnneal 0-D buffers mutate in-place (same data_ptr) with exact endpoints."""
    m = v25_arms.build_v25_model("H3_RegAnneal", seed=4829)
    ptrs = (m.anchor_buf.data_ptr(), m.memory.drop_buf.data_ptr(), m.pointer.drop_buf.data_ptr())
    samples = {}
    for prog in (0.0, 0.50, 0.80, 0.90, 1.0):
        v25_arms.set_reg_anneal(m, prog, start=0.80)
        assert (m.anchor_buf.data_ptr(), m.memory.drop_buf.data_ptr(), m.pointer.drop_buf.data_ptr()) == ptrs
        samples[str(prog)] = dict(
            anchor=round(float(m.anchor_buf.item()), 6),
            static_drop=round(float(m.memory.drop_buf.item()), 6),
            ptr_drop=round(float(m.pointer.drop_buf.item()), 6),
        )
    assert math.isclose(samples["0.8"]["anchor"], 0.08, abs_tol=1e-6)
    assert math.isclose(samples["0.8"]["static_drop"], 0.15, abs_tol=1e-6)
    assert math.isclose(samples["0.8"]["ptr_drop"], 0.10, abs_tol=1e-6)
    assert math.isclose(samples["1.0"]["anchor"], 0.01, abs_tol=1e-6)
    assert math.isclose(samples["1.0"]["static_drop"], 0.0, abs_tol=1e-6)
    assert math.isclose(samples["1.0"]["ptr_drop"], 0.0, abs_tol=1e-6)
    return samples


def proof_c_h4_zero_floor_and_mini_train() -> dict:
    """Proof C: H4 schedule floor 0.005 + FP32 TailEMA + final 5% bias freeze on mini train_v25."""
    f0_end = v25_pilot.schedule_factor_v25(1000, 1000, zero_floor=False)
    h4_end = v25_pilot.schedule_factor_v25(1000, 1000, zero_floor=True)
    assert math.isclose(f0_end, 0.10, abs_tol=1e-9)
    assert math.isclose(h4_end, 0.005, abs_tol=1e-9)

    # Mini 20-step synthetic schedule through full train_v25 on GHN_DreamStack!
    rng = np.random.default_rng(42)
    docs = [rng.integers(0, v11_core.V, size=48, dtype=np.uint16) for _ in range(40)]
    sched = v11_data.PackedSchedule({"en": docs}, batch=2, context=32, seed=4829)
    m = v25_arms.build_v25_model("GHN_DreamStack", seed=4829)
    hist = v25_pilot.train_v25(m, sched, torch.device("cpu"), compile_model=False, dispatch="exact")
    assert hist["tail_ema"] is not None and hist["tail_ema"]["ema_updates"] >= 2
    assert hist["moe_health"]["dropped"] == 0
    assert hist["moe_health"]["experts"] == 18 and hist["moe_health"]["top_k"] == 3
    assert hist["tokens"] == sched.tokens
    return dict(
        f0_end_factor=f0_end,
        h4_end_factor=h4_end,
        ghn_mini_steps=hist["steps"],
        ghn_mini_tokens=hist["tokens"],
        ema_updates=hist["tail_ema"]["ema_updates"],
        dropped=hist["moe_health"]["dropped"],
    )


def proof_d_n2_skiphash_and_sinkhorn() -> dict:
    """Proof D: N2_SkipHashEngram 8-slice coverage + exact unit-RMS Sinkhorn invariance."""
    c = v11_models.Config()
    s = v25_arms.SkipHashStatic(c)
    g = torch.Generator().manual_seed(7)
    x = torch.randint(0, v11_core.V, (8, 128), generator=g)
    x[:, 0] = v11_core.BOS
    a, b = v11_core.history_ids(x, None)
    out = s(a, b, x)
    assert out.shape == (8, 128, 128)
    assert sum(p.numel() for p in s.tables.parameters()) == 8_388_608

    # Verify exact 1.0 active-row RMS on [262144, 16] vs [65536, 64]
    u64 = torch.zeros(1024, 64)
    u64[:128] = torch.randn(128, 64, generator=g)
    u16 = torch.zeros(4096, 16)
    u16[:512] = torch.randn(512, 16, generator=g)
    d64 = v11_optim.balance_direction(u64)
    d16 = v11_optim.balance_direction(u16)
    rms64 = float(d64[:128].square().mean().sqrt())
    rms16 = float(d16[:512].square().mean().sqrt())
    assert math.isclose(rms64, 1.0, rel_tol=1e-4) and math.isclose(rms16, 1.0, rel_tol=1e-4)
    return dict(table_params=8_388_608, rms_64=round(rms64, 6), rms_16=round(rms16, 6))


def proof_e_n3_contrastive_gradient_theorem() -> dict:
    """Proof E: Verify N3_OddsRoute gives exact zero-sum contrastive grads to ALL 18/18 experts."""
    g = torch.Generator().manual_seed(17)
    x = torch.randn(16, 512, generator=g)
    bias = torch.zeros(18)

    r_plain = torch.randn(18, 512, generator=g) * 0.01
    r_plain.requires_grad_(True)
    ids0, prob0, _ = v25_arms.selection_v25(x, r_plain, bias, k=3, odds_theta=None)
    # Use a loss that weights selected prob non-uniformly across tokens
    w_tok = torch.randn(16, 3, generator=g)
    (prob0 * w_tok).sum().backward()
    nz_plain = int((r_plain.grad.norm(dim=1) > 0).sum().item())

    r_odds = r_plain.detach().clone().requires_grad_(True)
    theta = torch.tensor(v25_arms._INV_SOFTPLUS_025, requires_grad=True)
    ids1, prob1, _ = v25_arms.selection_v25(x, r_odds, bias, k=3, odds_theta=theta)
    assert torch.equal(ids0, ids1)
    # Even a uniform-across-selected loss (prob1.sum(-1) * tok_gain) gives ALL 18 rows grad!
    tok_gain = torch.randn(16, generator=g)
    (prob1.sum(-1) * tok_gain).sum().backward()
    nz_odds = int((r_odds.grad.norm(dim=1) > 0).sum().item())
    row_sum_err = float(r_odds.grad.sum(dim=0).abs().max().item())
    scale_min = float(prob1.sum(-1).min().item())
    scale_max = float(prob1.sum(-1).max().item())
    assert nz_odds == 18, f"expected all 18 router rows to get grad, got {nz_odds}"
    assert row_sum_err < 1e-5, f"contrastive gradient must be zero-sum across experts: {row_sum_err}"
    assert 0.0 < scale_min <= scale_max < 2.0
    assert float(theta.grad.abs().item()) > 0.0
    return dict(
        plain_nonzero_rows_on_16tok=nz_plain,
        odds_nonzero_rows_on_uniform_loss=nz_odds,
        zero_sum_max_err=row_sum_err,
        scale_range=[round(scale_min, 5), round(scale_max, 5)],
        theta_grad=float(theta.grad.abs().item()),
    )


def proof_f_cache_parity_and_b3_guard() -> dict:
    """Proof F: Decode cache parity (G2, N4, GHN_DreamStack) + BayesianCopyGuard B3 bound verification."""
    g = torch.Generator().manual_seed(33)
    seq = torch.randint(0, v11_core.V, (1, 24), generator=g)
    seq[0, 0] = v11_core.BOS
    seq[0, 12] = v11_core.BOS
    # Inject repeated n-gram in doc 1 to exercise CopyDoc + Witness + DualCopyDoc + B3
    seq[0, 18:22] = seq[0, 13:17]

    cache_errs = {}
    for arm in ("G2_NoPEKeyShift", "N4_DualCopyDoc", "GHN_DreamStack"):
        m = v25_arms.build_v25_model(arm, seed=4829)
        m.eval()
        for blk in m.layers:
            if blk.experts is not None:
                blk.experts.path = "exact"
        # Perturb G2 theta & N4 head_ctrl slightly so shift & recency are non-trivial during cache test!
        with torch.no_grad():
            if "g2" in m.v25_flags:
                for blk in m.layers:
                    blk.kshift_theta.fill_(0.4)
            if "n4" in m.v25_flags:
                m.pointer.head_ctrl.bias.copy_(torch.tensor([0.3, -0.4, 0.2, -0.15]))
                m.pointer.w_sharp.copy_(torch.tensor([0.2, -0.1]))
                m.pointer.u_cmp.copy_(torch.tensor([0.1, 0.2, 0.15]))
        with torch.no_grad():
            lp_full, _ = m(seq)
            cache = m.make_cache()
            # Prefill first 10 tokens, then step token-by-token through BOS at 12 and repeat at 18..22!
            lp_parts = [m(seq[:, :10], cache=cache)[0]]
            for t in range(10, seq.size(1)):
                lp_parts.append(m(seq[:, t : t + 1], cache=cache)[0])
            lp_inc = torch.cat(lp_parts, dim=1)
            err = float((lp_full - lp_inc).abs().max().item())
            assert err < 5e-5, f"cache parity failed on {arm}: {err}"
            cache_errs[arm] = err

            # BayesianCopyGuard B3 check on N4 / GHN
            if arm in ("N4_DualCopyDoc", "GHN_DreamStack"):
                h, info = m.features(seq[:, :-1])
                logits = m.head(h).float()
                targets = seq[:, 1:]
                mask = targets.squeeze(0) != v11_core.BOS
                safe_t = targets.masked_fill(targets == v11_core.BOS, 0)
                log_base = F.log_softmax(logits, dim=-1).gather(-1, safe_t[..., None]).squeeze(-1).squeeze(0)
                probs_kora = v11_core.full_probs(logits, info["pointer"]).clamp_min(1e-30)
                log_kora = probs_kora.log().gather(-1, safe_t[..., None]).squeeze(-1).squeeze(0)
                lam = info["pointer"]["lam"].squeeze(0)
                doc_trace = torch.stack(
                    (log_base[mask], log_kora[mask], lam[mask], torch.ones_like(lam[mask]) * 4.0), dim=-1
                )
                rep = v11_bayes_guard.evaluate({"test": [doc_trace]}, [doc_trace])
                assert rep["domains"]["test"]["max_vs_Kora_bits"] <= 1.0 + 1e-8
                assert rep["domains"]["test"]["max_vs_min16_bits"] <= 5.0 + 1e-8
                cache_errs[arm + "_b3_max_vs_kora_bits"] = round(rep["domains"]["test"]["max_vs_Kora_bits"], 6)
        del m
        gc.collect()
    return cache_errs


def proof_g_n5_gf_mols_bijection() -> dict:
    """Proof G: Exhaustive proof that (i^j, i^(x*j)) in GF(64) and GF(128) is an exact MOLS-2 bijection."""
    res = {}
    for n, poly in ((64, 0x43), (128, 0x83)):
        ii = torch.arange(n)[:, None].expand(n, n)
        jj = torch.arange(n)[None, :].expand(n, n)
        j_mul2 = ((jj << 1) ^ torch.where((jj & (n >> 1)) != 0, poly, 0)) & (n - 1)
        c1 = (ii ^ jj).reshape(-1)
        c2 = (ii ^ j_mul2).reshape(-1)
        pairs = (c1 * n + c2).unique()
        assert len(pairs) == n * n, f"GF({n}) MOLS-2 bijection failed: {len(pairs)} != {n * n}"
        res[f"GF_{n}"] = dict(total_pairs=n * n, unique_pairs=len(pairs), poly=hex(poly))
    return res


def proof_h_grouped_abi_and_driver() -> dict:
    """Proof H: Strict grouped_mm ABI oracle for BOTH (12, 576, 2) and (18, 384, 3) + driver dry-run."""

    def cpu_grouped_oracle(a, b, *, offs):
        # Strictly validates int32 aligned ascending offs and computes exact per-group BF16 matmul
        assert a.ndim == 2 and b.ndim == 3 and offs.dtype == torch.int32 and len(offs) == len(b)
        out = a.new_zeros(a.size(0), b.size(2))
        prev = 0
        for e, end in enumerate(offs.tolist()):
            assert end > prev and end % 16 == 0
            out[prev:end] = torch.matmul(a[prev:end], b[e])
            prev = end
        return out

    r12 = v25_pilot.qualify_grouped_v25("cpu", experts=12, width=576, top_k=2, tokens=128, kernel=cpu_grouped_oracle)
    r18 = v25_pilot.qualify_grouped_v25("cpu", experts=18, width=384, top_k=3, tokens=128, kernel=cpu_grouped_oracle)

    # Dry-run CLI verification (0 network, 0 GPU)
    cmd = [
        sys.executable, "-B", str(HERE / "run_v25_dream.py"),
        "--mib", "64",
        "--models", "F0", "F0r", "G1", "H_Stack", "N_Stack", "GHN", "CUSTOM:g1+g3+n2+n3+h1+h2+h3+h4",
    ]
    out = subprocess.check_output(cmd, text=True, timeout=30)
    dry = json.loads(out)
    assert dry["mode"] == "offline_dry_run" and dry["payload_files"] == len(v25_pilot.V25_PAYLOAD)
    assert len(dry["arms"]) == 7
    return dict(
        grouped_12x576_cases=len(r12["cases"]),
        grouped_18x384_cases=len(r18["cases"]),
        driver_dry_run_sha=dry["source_sha"],
        driver_payload_files=dry["payload_files"],
    )


def proof_i_n1_n5_functional_neutrality() -> dict:
    """Proof I: Verify N1 CrossBus & N5 SemModMOLS are exact functional identities at zero-init."""
    g = torch.Generator().manual_seed(55)
    x = torch.randint(0, v11_core.V, (1, 16), generator=g)
    x[:, 0] = v11_core.BOS

    # 1. N1 CrossBus: zero-init bus_attn/bus_moe/mem_bus must match bypassed F0 path on same weights
    m_n1 = v25_arms.build_v25_model("N1_CrossBus", seed=4829)
    m_n1.eval()
    for blk in m_n1.layers:
        if blk.experts is not None:
            blk.experts.path = "exact"
    with torch.no_grad():
        l_n1 = m_n1.head(m_n1.features(x)[0]).float()
        # Disable CrossBus dynamically on the exact same trimmed weights
        m_n1.has_crossbus = False
        for blk in m_n1.layers:
            blk.bus_attn = None
            blk.bus_moe = None
        l_base = m_n1.head(m_n1.features(x)[0]).float()
        n1_err = float((l_n1 - l_base).abs().max().item())
    assert n1_err <= 2e-5, f"N1 zero-init functional identity failed: {n1_err}"

    # 2. N5 SemModMOLS: zero-init eta1/eta2/w_match/w_sharp/mod_b must match plain Semantic on same weights
    c = v11_models.Config()
    bank = v11_semantic.SharedSemBank(c, "xor")
    sem_plain = v11_semantic.Semantic(c, "xor")
    sem_mols = v25_arms.ModMOLSSemantic(c, "xor", wake_init=False)
    with torch.no_grad():
        sem_mols.pre.weight.copy_(sem_plain.pre.weight)
        sem_mols.query.weight.copy_(sem_plain.query.weight)
        sem_mols.log_tau.copy_(sem_plain.log_tau)
        sem_mols.read.weight.copy_(sem_plain.read.weight)
        sem_mols.out.weight.copy_(sem_plain.out.weight)
        sem_mols.gate.weight.copy_(sem_plain.gate.weight)
        sem_mols.gate.bias.copy_(sem_plain.gate.bias)
    sem_plain.eval()
    sem_mols.eval()
    h = torch.randn(1, 16, c.d, generator=g)
    with torch.no_grad():
        d0, d1 = {}, {}
        o0 = sem_plain(h, d0, bank)
        o1 = sem_mols(h, d1, bank)
        n5_err = float((o0 - o1).abs().max().item())
        slot_eq = bool(torch.equal(d0["slots"], d1["slots"]))
    assert slot_eq and n5_err <= 2e-5, f"N5 zero-init functional identity failed: slot_eq={slot_eq} err={n5_err}"
    return dict(n1_zero_init_err=n1_err, n5_zero_init_err=n5_err, n5_slots_identical=slot_eq)


def proof_j_fullgraph_zero_recompile_ghn() -> dict:
    """Proof J: torch.compile(fullgraph=True, dynamic=False) on full GHN_DreamStack with H3 mutation = 0 breaks, 1 compile."""
    m = v25_arms.build_v25_model("GHN_DreamStack", seed=4829)
    m.train()
    m.configure_dispatch("tiled")
    step_graph = v25_pilot.training_graph_v25(m)
    compile_calls = [0]

    def counting_aot_eager(gm, example_inputs):
        compile_calls[0] += 1
        return torch._dynamo.backends.debugging.aot_eager(gm, example_inputs)

    compiled = torch.compile(step_graph, fullgraph=True, dynamic=False, backend=counting_aot_eager)
    g = torch.Generator().manual_seed(11)
    x = torch.randint(0, v11_core.V, (2, 32), generator=g)
    x[:, 0] = v11_core.BOS
    y = torch.randint(0, v11_core.V, (2, 32), generator=g)
    prep = v11_core.masks(x, None, None, None)
    draws = (torch.rand(2, 1, 1, generator=g), torch.rand(2, 32, generator=g))
    torch._dynamo.reset()
    losses = {}
    for prog in (0.50, 0.85, 0.95, 1.00):
        v25_arms.set_reg_anneal(m, prog, start=0.80)
        loss, _, _, _ = compiled(x, y, prep, draws)
        loss.backward()
        m.zero_grad(set_to_none=True)
        losses[f"{prog:.2f}"] = round(float(loss.detach()), 4)
    breaks = dict(torch._dynamo.utils.counters["graph_break"])
    assert compile_calls[0] == 1, f"expected exactly 1 compile across 4 H3 mutations, got {compile_calls[0]}"
    assert not breaks, f"expected 0 graph breaks, got {breaks}"
    assert losses["1.00"] != losses["0.50"], "H3 buffer mutation did not affect compiled loss"
    del m
    gc.collect()
    return dict(compile_count=compile_calls[0], graph_breaks=0, losses_by_progress=losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="audit_v25_dream_cpu.json", help="JSON report path or - for stdout")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr if args.out == "-" else sys.stdout):
        result = audit()
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.out == "-":
        print(payload)
    else:
        Path(args.out).write_text(payload + "\n", encoding="utf8")


def audit():
    t0 = time.perf_counter()
    print("=== STAGE 0: KORA v2.5 UNIFIED DREAM PORTFOLIO CPU AUDIT (0% GPU, 0 CU) ===", flush=True)

    # 1. Build F0 reference logits & exact FLOPs
    f0 = v25_arms.build_v25_model("F0_KoraV2_Freeze", seed=4829)
    f0_flops = exact_flops_1x16(f0)
    g = torch.Generator().manual_seed(77)
    x_init = torch.randint(0, v11_core.V, (2, 32), generator=g)
    x_init[:, 0] = v11_core.BOS
    y_init = torch.randint(0, v11_core.V, (2, 32), generator=g)
    with torch.no_grad():
        f0.eval()
        for blk in f0.layers:
            if blk.experts is not None:
                blk.experts.path = "exact"
        f0_logits = f0.head(f0.features(x_init)[0]).float()
    del f0
    gc.collect()

    arm_tokens = [*v25_arms.ARM_SPECS.keys(), "CUSTOM:g1+g3+n2+n3+h1+h2+h3+h4"]
    neutral_arms = {
        "F0_KoraV2_Freeze", "G2_NoPEKeyShift", "G3_DepthBackout", "C1_CanonFast",
        "H1_CleanSinkhorn", "H2_TriMemNorMuon", "H3_RegAnneal", "H4_ZeroFloorTailEMA",
    }

    report = dict(
        expected_stored=EXPECTED_STORED,
        expected_active=EXPECTED_ACTIVE,
        f0_flops_1x16=f0_flops,
        arms={},
        proofs={},
    )

    for tok in arm_tokens:
        m = v25_arms.build_v25_model(tok, seed=4829)
        name = m.arena_name
        flags = m.v25_flags
        cen = v25_arms.v25_census(m)
        flp = exact_flops_1x16(m)
        dflop = flp - f0_flops
        leak = audit_leakage(m)

        with torch.no_grad():
            m.eval()
            for blk in m.layers:
                if blk.experts is not None:
                    blk.experts.path = "exact"
            ml = m.head(m.features(x_init)[0]).float()
            init_diff = float((ml - f0_logits).abs().max().item())

        assert cen["stored_params"] == EXPECTED_STORED, f"{name} stored={cen['stored_params']}"
        assert cen["active_params"] == EXPECTED_ACTIVE, f"{name} active={cen['active_params']}"
        assert dflop == 0, f"{name} dFLOP16={dflop}"
        assert leak["future_max_abs"] == 0.0, f"{name} future leak: {leak}"
        assert leak["cross_bos_max_abs"] == 0.0, f"{name} bos leak: {leak}"
        assert leak["mid_doc_col0_max_abs"] == 0.0, f"{name} mid_doc leak: {leak}"
        if name in neutral_arms:
            assert init_diff <= 2e-5, f"{name} non-neutral init_diff={init_diff}"

        # Optimizer ownership + 2-step gradient check (step 2 verifies 2-hop zero-init params like N5 mod_a/u2)
        m.train()
        for blk in m.layers:
            if blk.experts is not None:
                blk.experts.path = "exact"
        opt = v25_optim.build_v25_optimizer(m, torch.device("cpu"))
        opt_sum = v25_optim.summarize_optimizer(m, opt)
        assert set(opt_sum["sinkhorn_tensors"]) == {
            "emb.weight", "memory.tables.0.weight", "memory.tables.1.weight"
        }, f"{name} sinkhorn mismatch: {opt_sum['sinkhorn_tensors']}"
        if "h2" in flags:
            assert opt_sum["muon_tensors"] == 87, f"{name} expected 87 muon tensors, got {opt_sum['muon_tensors']}"
            for entry in opt_sum["muon_shapes"]:
                r = min(entry["shape"][-2:])
                assert r % 32 == 0, f"{name} H2 muon shape not 32-aligned: {entry}"
        else:
            assert opt_sum["muon_tensors"] == 76, f"{name} expected 76 muon tensors, got {opt_sum['muon_tensors']}"

        new_max_grad = {pn: 0.0 for pn, _ in m.named_parameters() if _is_new_param(pn, flags)}
        losses = []
        for s_idx in range(2):
            opt.zero_grad(set_to_none=True)
            loss, _ = m.objective(x_init, y_init)
            loss.backward()
            for pn, p in m.named_parameters():
                if pn in new_max_grad and p.grad is not None:
                    new_max_grad[pn] = max(new_max_grad[pn], float(p.grad.norm().item()))
            gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
            assert math.isfinite(float(loss.detach())) and math.isfinite(gn)
            opt.step()
            losses.append(round(float(loss.detach()), 5))

        zero_new = [k for k, v in new_max_grad.items() if v == 0.0]
        assert not zero_new, f"{name} zero grad after 2 steps on: {zero_new}"

        print(
            f"  PASS {name:30s} | P={cen['stored_params']:,} A={cen['active_params']:,} "
            f"| dFLOP={dflop:+d} | init={init_diff:.1e} | leak=0/0/0 | muon={opt_sum['muon_tensors']} "
            f"| grads={len(new_max_grad)}/{len(new_max_grad)} | L={losses[0]:.4f}->{losses[1]:.4f}",
            flush=True,
        )
        report["arms"][name] = dict(
            census=cen,
            dflop16=dflop,
            init_diff_vs_f0=init_diff,
            leakage=leak,
            optimizer=opt_sum,
            new_param_grads_nonzero=len(new_max_grad),
            step_losses=losses,
        )
        del m, opt
        gc.collect()

    print("\n=== DEEP MECHANISTIC PROOFS (A-J) ===", flush=True)
    for key, fn in (
        ("A_H1_CleanSinkhorn_12step", proof_a_h1_clean_sinkhorn),
        ("B_H3_RegAnneal_Buffers", proof_b_h3_reg_anneal),
        ("C_H4_ZeroFloor_TailEMA_GHN", proof_c_h4_zero_floor_and_mini_train),
        ("D_N2_SkipHash_SinkhornRMS", proof_d_n2_skiphash_and_sinkhorn),
        ("E_N3_ContrastiveGradTheorem", proof_e_n3_contrastive_gradient_theorem),
        ("F_CacheParity_And_B3Guard", proof_f_cache_parity_and_b3_guard),
        ("G_N5_GF_MOLS2_Bijection", proof_g_n5_gf_mols_bijection),
        ("H_GroupedABI_And_Driver", proof_h_grouped_abi_and_driver),
        ("I_N1_N5_FunctionalNeutrality", proof_i_n1_n5_functional_neutrality),
        ("J_Fullgraph_ZeroRecompile_GHN", proof_j_fullgraph_zero_recompile_ghn),
    ):
        res = fn()
        report["proofs"][key] = res
        print(f"  PASS {key:30s} | {res}", flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    report["elapsed_seconds"] = elapsed
    report["total_arms_passed"] = len(arm_tokens)
    report["total_proofs_passed"] = len(report["proofs"])

    print(
        f"=== ALL {len(arm_tokens)}/{len(arm_tokens)} ARMS + {len(report['proofs'])}/{len(report['proofs'])} PROOFS PASSED in {elapsed}s ===",
        flush=True,
    )
    return report


if __name__ == "__main__":
    main()
