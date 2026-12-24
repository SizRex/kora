"""Pure-CPU (0% GPU) parity, leakage, memory-complexity, and Triton AST audit
for blackwell_flash_copydoc_ce.py against v11_core.py and v25_arms.py.
"""

from __future__ import annotations

import ast
import copy
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Guarantee pure CPU execution regardless of host environment.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

THIS_DIR = Path(__file__).resolve().parent
DOCS_DIR = THIS_DIR.parent / "docs"
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import torch
import torch.nn.functional as F

import v11_core
import v11_models
import v25_arms
import blackwell_flash_copydoc_ce as flash_mod


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _make_packed_batch(
    bsz: int,
    seqlen: int,
    vocab: int,
    bos_id: int,
    seed: int,
    *,
    repeat_prob: float = 0.35,
    ignore_prob: float = 0.08,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic packed multi-document token streams with rich n-gram repeats."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Use a compact active token pool so same/two/Witness hits fire densely.
    pool_size = min(vocab, 64)
    x = torch.randint(0, pool_size, (bsz, seqlen), generator=g, dtype=torch.long)
    y = torch.randint(0, pool_size, (bsz, seqlen), generator=g, dtype=torch.long)

    # Inject explicit repeated bigrams/trigrams inside documents to stress Witness & target_mass.
    for b in range(bsz):
        for t in range(3, seqlen):
            if torch.rand((), generator=g).item() < repeat_prob:
                src_t = int(torch.randint(1, t, (), generator=g).item())
                x[b, t] = x[b, src_t]
                if t + 1 < seqlen and src_t + 1 < t:
                    x[b, t + 1] = x[b, src_t + 1]
                    y[b, t] = x[b, src_t + 1]
                else:
                    y[b, t] = x[b, src_t]

    # Insert packed BOS boundaries at diverse positions (start, middle, consecutive, end).
    for b in range(bsz):
        cuts = sorted({0 if b % 2 == 0 else 7, seqlen // 3, (2 * seqlen) // 3, seqlen - 1})
        if seqlen > 20 and b % 2 == 1:
            cuts.append(seqlen // 3 + 1)  # consecutive BOS tokens
        for c in cuts:
            if 0 <= c < seqlen:
                x[b, c] = bos_id

    # Mark next-token BOS positions and random padding positions as ignore_index = -100.
    y = y.masked_fill(x == bos_id, -100)
    if seqlen > 1:
        next_is_bos = F.pad(x[:, 1:] == bos_id, (0, 1), value=False)
        y = y.masked_fill(next_is_bos, -100)
    rand_ignore = torch.rand((bsz, seqlen), generator=g) < ignore_prob
    y = y.masked_fill(rand_ignore, -100)
    return x, y


def test_copydoc_full_parity() -> Dict[str, float]:
    print("=== Test 1: CopyDoc (1x64) + v11_core.likelihood Exact Forward & Backward Parity ===")
    torch.manual_seed(1234)
    bsz, seqlen, dim, vocab = 2, 73, 64, 128
    bos_id, missing_id = v11_core.BOS, v11_core.MISSING

    cfg = v11_models.Config(d=dim, ff=128, context=128, pointer_dropout=0.0)
    ref_ptr_mod = v11_core.CopyDoc(cfg)

    # Perturb scalar parameters away from defaults so every gradient branch is nontrivial.
    with torch.no_grad():
        ref_ptr_mod.log_scale.fill_(0.25)
        ref_ptr_mod.beta1.fill_(1.35)
        ref_ptr_mod.beta2.fill_(1.85)
        ref_ptr_mod.witness.credit.fill_(0.72)
        ref_ptr_mod.witness.trust.fill_(0.41)
        ref_ptr_mod.confidence.fill_(-0.48)
        ref_ptr_mod.gate.weight.normal_(0.0, 0.15)
        ref_ptr_mod.gate.bias.fill_(-0.75)

    fl_ptr_mod = copy.deepcopy(ref_ptr_mod)
    fl_ptr_mod_lik = copy.deepcopy(ref_ptr_mod)

    x, y = _make_packed_batch(bsz, seqlen, vocab, bos_id, seed=42)
    prev2, prev = v11_core.history_ids(x, None)
    _, allowed = v11_core.masks(x, None, None)
    doc_id = (x == bos_id).cumsum(dim=1, dtype=torch.int32)

    h_base = torch.randn(bsz, seqlen, dim) * 0.5
    w_base = torch.randn(vocab, dim) * 0.15
    z_loss = 1e-4
    anchor_w = 0.08

    # ---- Reference (v11_core.CopyDoc + v11_core.likelihood) ----
    h_ref = h_base.clone().detach().requires_grad_(True)
    w_ref = w_base.clone().detach().requires_grad_(True)
    ptr_ref = ref_ptr_mod(h_ref, x, prev2, prev, allowed, None)
    mix_ref, base_ref, z_ref = v11_core.likelihood(h_ref, w_ref, y, ptr_ref, chunk=29, z_loss=z_loss)
    n_valid = (y >= 0).sum().clamp_min(1)
    loss_ref = (mix_ref + z_ref).sum() / n_valid + anchor_w * base_ref.sum() / n_valid
    loss_ref.backward()

    # ---- Flash Path A: apply_flash_copydoc + FusedLinearCopyCE (zero-recompute) ----
    h_fl = h_base.clone().detach().requires_grad_(True)
    w_fl = w_base.clone().detach().requires_grad_(True)
    ptr_fl = flash_mod.apply_flash_copydoc(
        fl_ptr_mod, h_fl, x, prev2, prev, doc_id=doc_id, y=y,
        bos_id=bos_id, missing_id=missing_id, block_m=32, block_n=32, use_triton=False,
    )
    ce_mod = flash_mod.FusedLinearCopyCE(chunk=29, use_triton=False)
    out_fl = ce_mod(h_fl, w_fl, y, ptr_fl, z_loss=z_loss, anchor_weight=anchor_w)
    out_fl["loss"].backward()

    # ---- Flash Path B: apply_flash_copydoc + FusedLinearCopyCE.likelihood (per-token autograd) ----
    h_fl2 = h_base.clone().detach().requires_grad_(True)
    w_fl2 = w_base.clone().detach().requires_grad_(True)
    ptr_fl2 = flash_mod.apply_flash_copydoc(
        fl_ptr_mod_lik, h_fl2, x, prev2, prev, doc_id=doc_id, y=y,
        bos_id=bos_id, missing_id=missing_id, block_m=24, block_n=28, use_triton=False,
    )
    mix_fl2, base_fl2, z_fl2 = ce_mod.likelihood(h_fl2, w_fl2, y, ptr_fl2, z_loss=z_loss)
    loss_fl2 = (mix_fl2 + z_fl2).sum() / n_valid + anchor_w * base_fl2.sum() / n_valid
    loss_fl2.backward()

    # Compare all forward outputs
    fwd_errs = {
        "loss": _max_abs(out_fl["loss"], loss_ref),
        "mix": _max_abs(out_fl["mix"], mix_ref),
        "base": _max_abs(out_fl["base"], base_ref),
        "z_loss": _max_abs(out_fl["z_loss"], z_ref),
        "peak(log_p_max)": _max_abs(ptr_fl["log_p_max"], ptr_ref["log_p_max"]),
        "target_mass": _max_abs(ptr_fl["target_mass"], ptr_ref["target_mass"]),
        "gate_logit": _max_abs(ptr_fl["gate_logit"], ptr_ref["gate_logit"]),
        "lam": _max_abs(ptr_fl["lam"], ptr_ref["lam"]),
        "lift": _max_abs(ptr_fl["lift"], ptr_ref["lift"]),
        "lik_loss": _max_abs(loss_fl2, loss_ref),
        "lik_mix": _max_abs(mix_fl2, mix_ref),
    }

    # Compare all backward gradients
    bwd_errs = {
        "dH": _max_abs(h_fl.grad, h_ref.grad),
        "dW": _max_abs(w_fl.grad, w_ref.grad),
        "dQ": _max_abs(fl_ptr_mod.q.weight.grad, ref_ptr_mod.q.weight.grad),
        "dK": _max_abs(fl_ptr_mod.k.weight.grad, ref_ptr_mod.k.weight.grad),
        "dV": _max_abs(fl_ptr_mod.v.weight.grad, ref_ptr_mod.v.weight.grad),
        "d_qn": _max_abs(fl_ptr_mod.qn.weight.grad, ref_ptr_mod.qn.weight.grad),
        "d_kn": _max_abs(fl_ptr_mod.kn.weight.grad, ref_ptr_mod.kn.weight.grad),
        "d_log_scale": _max_abs(fl_ptr_mod.log_scale.grad, ref_ptr_mod.log_scale.grad),
        "d_beta1": _max_abs(fl_ptr_mod.beta1.grad, ref_ptr_mod.beta1.grad),
        "d_beta2": _max_abs(fl_ptr_mod.beta2.grad, ref_ptr_mod.beta2.grad),
        "d_credit": _max_abs(fl_ptr_mod.witness.credit.grad, ref_ptr_mod.witness.credit.grad),
        "d_trust": _max_abs(fl_ptr_mod.witness.trust.grad, ref_ptr_mod.witness.trust.grad),
        "d_gate_w": _max_abs(fl_ptr_mod.gate.weight.grad, ref_ptr_mod.gate.weight.grad),
        "d_gate_b": _max_abs(fl_ptr_mod.gate.bias.grad, ref_ptr_mod.gate.bias.grad),
        "d_confidence": _max_abs(fl_ptr_mod.confidence.grad, ref_ptr_mod.confidence.grad),
        "lik_dH": _max_abs(h_fl2.grad, h_ref.grad),
        "lik_dW": _max_abs(w_fl2.grad, w_ref.grad),
        "lik_d_credit": _max_abs(fl_ptr_mod_lik.witness.credit.grad, ref_ptr_mod.witness.credit.grad),
        "lik_d_confidence": _max_abs(fl_ptr_mod_lik.confidence.grad, ref_ptr_mod.confidence.grad),
    }

    for k, v in fwd_errs.items():
        print(f"  [FWD] {k:18s}: max_abs = {v:.3e}")
        assert v < 1e-5, f"CopyDoc forward mismatch on {k}: {v}"
    for k, v in bwd_errs.items():
        print(f"  [BWD] {k:18s}: max_abs = {v:.3e}")
        assert v < 1e-5, f"CopyDoc backward mismatch on {k}: {v}"

    # Verify non-trivial gradients (no silent zero-grad bugs).
    for name, g in [
        ("dH", h_fl.grad), ("dW", w_fl.grad), ("dQ", fl_ptr_mod.q.weight.grad),
        ("dK", fl_ptr_mod.k.weight.grad), ("dV", fl_ptr_mod.v.weight.grad),
        ("d_beta1", fl_ptr_mod.beta1.grad), ("d_beta2", fl_ptr_mod.beta2.grad),
        ("d_credit", fl_ptr_mod.witness.credit.grad), ("d_trust", fl_ptr_mod.witness.trust.grad),
        ("d_confidence", fl_ptr_mod.confidence.grad),
    ]:
        assert float(g.abs().max().item()) > 1e-6, f"Suspicious near-zero grad for {name}"

    return {"max_fwd": max(fwd_errs.values()), "max_bwd": max(bwd_errs.values())}


def test_dual_copydoc_full_parity() -> Dict[str, float]:
    print("\n=== Test 2: N4_DualCopyDoc (2x32 + recency + is_self + sharp) Exact Parity ===")
    torch.manual_seed(5678)
    bsz, seqlen, dim, vocab = 2, 69, 64, 128
    bos_id, missing_id = v11_core.BOS, v11_core.MISSING

    cfg = v11_models.Config(d=dim, ff=128, context=128, pointer_dropout=0.0)
    ref_dual = v25_arms.DualCopyDoc(cfg)

    with torch.no_grad():
        ref_dual.log_scale.copy_(torch.tensor([0.30, -0.20]))
        ref_dual.beta1.copy_(torch.tensor([1.40, 0.35]))
        ref_dual.beta2.copy_(torch.tensor([1.90, 0.45]))
        ref_dual.witness[0].credit.fill_(0.68)
        ref_dual.witness[0].trust.fill_(0.42)
        ref_dual.witness[1].credit.fill_(0.31)
        ref_dual.witness[1].trust.fill_(0.23)
        ref_dual.gate.weight.normal_(0.0, 0.12)
        ref_dual.gate.bias.fill_(-0.60)
        ref_dual.confidence.fill_(-0.45)
        ref_dual.head_ctrl.weight.normal_(0.0, 0.15)
        ref_dual.head_ctrl.bias.copy_(torch.tensor([0.2, -0.3, 0.4, -0.15]))
        ref_dual.w_sharp.copy_(torch.tensor([0.27, -0.19]))
        ref_dual.u_cmp.copy_(torch.tensor([0.33, -0.25, 0.41]))
        ref_dual.self_bias_1.fill_(0.37)

    fl_dual = copy.deepcopy(ref_dual)

    x, y = _make_packed_batch(bsz, seqlen, vocab, bos_id, seed=99)
    prev2, prev = v11_core.history_ids(x, None)
    _, allowed = v11_core.masks(x, None, None)
    doc_id = (x == bos_id).cumsum(dim=1, dtype=torch.int32)

    h_base = torch.randn(bsz, seqlen, dim) * 0.5
    w_base = torch.randn(vocab, dim) * 0.15
    z_loss = 1e-4
    anchor_w = 0.08
    n_valid = (y >= 0).sum().clamp_min(1)

    h_ref = h_base.clone().detach().requires_grad_(True)
    w_ref = w_base.clone().detach().requires_grad_(True)
    ptr_ref = ref_dual(h_ref, x, prev2, prev, allowed, None)
    mix_ref, base_ref, z_ref = v11_core.likelihood(h_ref, w_ref, y, ptr_ref, chunk=23, z_loss=z_loss)
    loss_ref = (mix_ref + z_ref).sum() / n_valid + anchor_w * base_ref.sum() / n_valid
    loss_ref.backward()

    h_fl = h_base.clone().detach().requires_grad_(True)
    w_fl = w_base.clone().detach().requires_grad_(True)
    ptr_fl = flash_mod.apply_flash_dual_copydoc(
        fl_dual, h_fl, x, prev2, prev, doc_id=doc_id, y=y,
        bos_id=bos_id, missing_id=missing_id, block_m=24, block_n=32, use_triton=False,
    )
    ce_mod = flash_mod.FusedLinearCopyCE(chunk=23, use_triton=False)
    out_fl = ce_mod(h_fl, w_fl, y, ptr_fl, z_loss=z_loss, anchor_weight=anchor_w)
    out_fl["loss"].backward()

    fwd_errs = {
        "loss": _max_abs(out_fl["loss"], loss_ref),
        "mix": _max_abs(out_fl["mix"], mix_ref),
        "base": _max_abs(out_fl["base"], base_ref),
        "z_loss": _max_abs(out_fl["z_loss"], z_ref),
        "peak(log_p_max)": _max_abs(ptr_fl["log_p_max"], ptr_ref["log_p_max"]),
        "target_mass": _max_abs(ptr_fl["target_mass"], ptr_ref["target_mass"]),
        "gate_logit": _max_abs(ptr_fl["gate_logit"], ptr_ref["gate_logit"]),
        "pi0": _max_abs(ptr_fl["pi0"], ptr_ref["pi0"]),
        "lift": _max_abs(ptr_fl["lift"], ptr_ref["lift"]),
    }

    bwd_errs = {
        "dH": _max_abs(h_fl.grad, h_ref.grad),
        "dW": _max_abs(w_fl.grad, w_ref.grad),
    }
    for (name, p_fl), (_, p_ref) in zip(fl_dual.named_parameters(), ref_dual.named_parameters(), strict=True):
        assert p_fl.grad is not None and p_ref.grad is not None, f"Missing grad on {name}"
        bwd_errs[f"param.{name}"] = _max_abs(p_fl.grad, p_ref.grad)

    for k, v in fwd_errs.items():
        print(f"  [FWD] {k:22s}: max_abs = {v:.3e}")
        assert v < 1e-5, f"DualCopyDoc forward mismatch on {k}: {v}"
    for k, v in bwd_errs.items():
        print(f"  [BWD] {k:22s}: max_abs = {v:.3e}")
        assert v < 1e-5, f"DualCopyDoc backward mismatch on {k}: {v}"

    return {"max_fwd": max(fwd_errs.values()), "max_bwd": max(bwd_errs.values())}


def test_edge_cases() -> Dict[str, float]:
    print("\n=== Test 3: Edge-Case Stress Tests (Clamps, Ties, Subnormal Mass, No-Witness, No-Ptr) ===")
    bos_id, missing_id = v11_core.BOS, v11_core.MISSING
    errs: Dict[str, float] = {}

    # 3A. Saturated Witness local (== 3.0) and lift (== +-3.0) + tied peak scores (zero Q/K).
    torch.manual_seed(777)
    bsz, seqlen, dim, vocab = 2, 40, 64, 64
    cfg = v11_models.Config(d=dim, ff=128, context=128, pointer_dropout=0.0)
    ref_m = v11_core.CopyDoc(cfg)
    with torch.no_grad():
        ref_m.q.weight.zero_()
        ref_m.k.weight.zero_()  # forces exact multi-way ties in peak = amax(S_1)
        ref_m.beta1.fill_(0.0)
        ref_m.beta2.fill_(0.0)
        ref_m.witness.credit.fill_(0.5)
        ref_m.witness.trust.fill_(0.5)
        ref_m.gate.weight.normal_(0.0, 0.2)
    fl_m = copy.deepcopy(ref_m)

    x = torch.full((bsz, seqlen), 5, dtype=torch.long)  # every token repeats -> huge hit ratio
    x[:, 0] = bos_id
    y = torch.full((bsz, seqlen), 5, dtype=torch.long)
    y[:, 0] = -100
    prev2, prev = v11_core.history_ids(x, None)
    _, allowed = v11_core.masks(x, None, None)
    doc_id = (x == bos_id).cumsum(dim=1, dtype=torch.int32)
    h_in = torch.randn(bsz, seqlen, dim) * 0.4
    w_in = torch.randn(vocab, dim) * 0.2

    h1 = h_in.clone().requires_grad_(True)
    w1 = w_in.clone().requires_grad_(True)
    p1 = ref_m(h1, x, prev2, prev, allowed, None)
    m1, b1, z1 = v11_core.likelihood(h1, w1, y, p1, chunk=16, z_loss=1e-4)
    ((m1 + z1).sum() / (y >= 0).sum() + 0.08 * b1.sum() / (y >= 0).sum()).backward()

    h2 = h_in.clone().requires_grad_(True)
    w2 = w_in.clone().requires_grad_(True)
    p2 = flash_mod.apply_flash_copydoc(
        fl_m, h2, x, prev2, prev, doc_id=doc_id, y=y,
        bos_id=bos_id, missing_id=missing_id, block_m=16, block_n=16, use_triton=False,
    )
    out2 = flash_mod.FusedLinearCopyCE(chunk=16, use_triton=False)(h2, w2, y, p2, z_loss=1e-4)
    out2["loss"].backward()

    errs["tied_dH"] = _max_abs(h2.grad, h1.grad)
    errs["tied_dQ"] = _max_abs(fl_m.q.weight.grad, ref_m.q.weight.grad)
    errs["tied_dV"] = _max_abs(fl_m.v.weight.grad, ref_m.v.weight.grad)
    errs["tied_d_credit"] = _max_abs(fl_m.witness.credit.grad, ref_m.witness.credit.grad)
    errs["tied_d_trust"] = _max_abs(fl_m.witness.trust.grad, ref_m.witness.trust.grad)
    assert max(errs.values()) < 1e-5, f"Tied/clamped edge-case failure: {errs}"

    # 3B. Subnormal tiny target_mass (1e-35), zero target_mass, and disabled tokens.
    h3 = (torch.randn(1, 16, dim) * 0.5).requires_grad_(True)
    w3 = (torch.randn(vocab, dim) * 0.15).requires_grad_(True)
    y3 = torch.randint(0, vocab, (1, 16))
    y3[0, 0] = -100
    pre_g = torch.randn(1, 16, requires_grad=True)
    en = torch.tensor([[True] * 12 + [False] * 4])
    mass_vals = torch.tensor([[0.0, 1e-35, 1e-20, 1e-8, 0.5, 0.99, 0.0, 1e-30, 0.2, 0.3, 1e-15, 0.8, 0.5, 0.0, 1e-35, 0.1]])
    mass3 = mass_vals.clone().requires_grad_(True)
    gw3 = torch.tensor(-0.35, requires_grad=True)

    ce_mod = flash_mod.FusedLinearCopyCE(chunk=5, use_triton=False)
    ptr3 = dict(pre_gate=pre_g, gate_logit=pre_g, enabled=en, target_mass_tensor=mass3, guard_weight=gw3)
    res3 = ce_mod(h3, w3, y3, ptr3, z_loss=1e-4, anchor_weight=0.08)
    res3["loss"].backward()
    for t_name, t_val in [("dH", h3.grad), ("dW", w3.grad), ("d_pg", pre_g.grad), ("d_mass", mass3.grad), ("d_gw", gw3.grad)]:
        assert bool(torch.isfinite(t_val).all()), f"Non-finite gradient in subnormal mass test: {t_name}"

    # Verify exact parity against FP64 oracle (exact even where FP32 naive division underflows at 1e-35!)
    h64 = h3.detach().double().requires_grad_(True)
    w64 = w3.detach().double().requires_grad_(True)
    pg64 = pre_g.detach().double().requires_grad_(True)
    ms64 = mass_vals.detach().double().requires_grad_(True)
    gw64 = gw3.detach().double().requires_grad_(True)
    logits64 = F.linear(h64, w64)
    lp64 = logits64.log_softmax(-1)
    base64 = F.nll_loss(lp64.view(-1, vocab), y3.view(-1), ignore_index=-100, reduction="none").view_as(y3)
    peak64 = lp64.detach().amax(-1)
    z64 = (logits64.logsumexp(-1).square() * 1e-4).masked_fill(y3 < 0, 0.0)
    g64 = pg64 + gw64 * ((peak64.clamp(-12.0, 0.0) + 3.0) / 3.0)
    mix64 = v11_core.mix_nll(base64, ms64, g64, en).masked_fill(y3 < 0, 0.0)
    n3 = (y3 >= 0).sum().clamp_min(1)
    ((mix64 + z64).sum() / n3 + 0.08 * base64.sum() / n3).backward()
    errs["subnormal_mix"] = float((res3["mix"].double() - mix64).abs().max().item())
    errs["subnormal_d_mass"] = float((mass3.grad.double() - ms64.grad).abs().max().item())
    errs["subnormal_d_pg"] = float((pre_g.grad.double() - pg64.grad).abs().max().item())
    assert errs["subnormal_mix"] < 1e-5 and errs["subnormal_d_mass"] < 1e-5 and errs["subnormal_d_pg"] < 1e-5

    # 3C. CopyDoc with witness=None and FusedLinearCopyCE with pointer=None (pure LM CE + z_loss).
    ref_nw = v11_core.CopyDoc(cfg)
    ref_nw.witness = None
    fl_nw = copy.deepcopy(ref_nw)
    hn1 = h_in.clone().requires_grad_(True)
    wn1 = w_in.clone().requires_grad_(True)
    pn1 = ref_nw(hn1, x, prev2, prev, allowed, None)
    mn1, bn1, zn1 = v11_core.likelihood(hn1, wn1, y, pn1, chunk=16, z_loss=1e-4)
    ((mn1 + zn1).sum() / (y >= 0).sum() + 0.08 * bn1.sum() / (y >= 0).sum()).backward()

    hn2 = h_in.clone().requires_grad_(True)
    wn2 = w_in.clone().requires_grad_(True)
    pn2 = flash_mod.apply_flash_copydoc(
        fl_nw, hn2, x, prev2, prev, doc_id=doc_id, y=y,
        bos_id=bos_id, missing_id=missing_id, block_m=16, block_n=16, use_triton=False,
    )
    out_nw = flash_mod.FusedLinearCopyCE(chunk=16, use_triton=False)(hn2, wn2, y, pn2, z_loss=1e-4)
    out_nw["loss"].backward()
    errs["nowitness_dH"] = _max_abs(hn2.grad, hn1.grad)
    assert errs["nowitness_dH"] < 1e-5

    hp1 = h_in.clone().requires_grad_(True)
    wp1 = w_in.clone().requires_grad_(True)
    loss_ce_ref = v11_core.chunked_loss_ce(hp1, wp1, y, chunk_tokens=16, z_loss=1e-4)
    loss_ce_ref.backward()
    hp2 = h_in.clone().requires_grad_(True)
    wp2 = w_in.clone().requires_grad_(True)
    out_ce = flash_mod.FusedLinearCopyCE(chunk=16, use_triton=False)(hp2, wp2, y, None, z_loss=1e-4)
    out_ce["loss"].backward()
    errs["noptr_loss"] = _max_abs(out_ce["loss"], loss_ce_ref)
    errs["noptr_dH"] = _max_abs(hp2.grad, hp1.grad)
    errs["noptr_dW"] = _max_abs(wp2.grad, wp1.grad)
    assert errs["noptr_loss"] < 1e-5 and errs["noptr_dH"] < 1e-5 and errs["noptr_dW"] < 1e-5

    for k, v in errs.items():
        print(f"  [EDGE] {k:18s}: max_abs = {v:.3e}")
    return errs


def test_causal_and_bos_isolation() -> Dict[str, float]:
    print("\n=== Test 4: Exact 0.0 Future Leakage & Exact 0.0 Cross-BOS Leakage ===")
    torch.manual_seed(2026)
    bsz, seqlen, dim, vocab = 2, 64, 64, 128
    bos_id, missing_id = v11_core.BOS, v11_core.MISSING
    cfg = v11_models.Config(d=dim, ff=128, context=128, pointer_dropout=0.0)

    # 3 packed documents: doc0=[0..19], doc1=[20..41] (BOS at 20), doc2=[42..63] (BOS at 42)
    x_a, y_a = _make_packed_batch(bsz, seqlen, vocab, bos_id, seed=314)
    x_a[:, 0] = bos_id
    x_a[:, 1:20] = torch.randint(0, 32, (bsz, 19))
    x_a[:, 20] = bos_id
    x_a[:, 21:42] = torch.randint(0, 32, (bsz, 21))
    x_a[:, 42] = bos_id
    x_a[:, 43:64] = torch.randint(0, 32, (bsz, 21))
    y_a = torch.randint(0, 32, (bsz, seqlen))
    y_a = y_a.masked_fill(x_a == bos_id, -100)

    h_a = torch.randn(bsz, seqlen, dim) * 0.5
    w_a = torch.randn(vocab, dim) * 0.15

    results: Dict[str, float] = {}
    for label, mod, apply_fn in [
        ("CopyDoc", v11_core.CopyDoc(cfg), flash_mod.apply_flash_copydoc),
        ("DualCopyDoc", v25_arms.DualCopyDoc(cfg), flash_mod.apply_flash_dual_copydoc),
    ]:
        with torch.no_grad():
            mod.gate.weight.normal_(0.0, 0.15)
            if hasattr(mod, "head_ctrl"):
                mod.head_ctrl.weight.normal_(0.0, 0.15)
                mod.w_sharp.fill_(0.25)
                mod.u_cmp.fill_(0.30)

        ce_mod = flash_mod.FusedLinearCopyCE(chunk=17, use_triton=False)

        # ---- 4A: Future leakage check (mutate t >= 33, inspect t < 33) ----
        t_cut = 33
        x_f = x_a.clone()
        y_f = y_a.clone()
        h_f = h_a.clone()
        x_f[:, t_cut:] = torch.randint(0, 32, (bsz, seqlen - t_cut))
        x_f[:, 42] = bos_id
        y_f[:, t_cut:] = torch.randint(0, 32, (bsz, seqlen - t_cut))
        y_f = y_f.masked_fill(x_f == bos_id, -100)
        h_f[:, t_cut:] = torch.randn(bsz, seqlen - t_cut, dim) * 2.0

        def run_slice(x_in, y_in, h_in, mask_loss_slice):
            h_var = h_in.clone().detach().requires_grad_(True)
            w_var = w_a.clone().detach().requires_grad_(True)
            p2, p1 = v11_core.history_ids(x_in, None)
            did = (x_in == bos_id).cumsum(dim=1, dtype=torch.int32)
            ptr = apply_fn(
                mod, h_var, x_in, p2, p1, doc_id=did, y=y_in,
                bos_id=bos_id, missing_id=missing_id, block_m=16, block_n=16, use_triton=False,
            )
            mix, base, z_pen = ce_mod.likelihood(h_var, w_var, y_in, ptr, z_loss=1e-4)
            loss = (mix[:, mask_loss_slice] + z_pen[:, mask_loss_slice] + 0.08 * base[:, mask_loss_slice]).sum()
            grad_h = torch.autograd.grad(loss, h_var)[0]
            return ptr, mix.detach(), base.detach(), grad_h.detach()

        ptr1, mix1, base1, gh1 = run_slice(x_a, y_a, h_a, slice(0, t_cut))
        ptr2, mix2, base2, gh2 = run_slice(x_f, y_f, h_f, slice(0, t_cut))

        fut_fwd = max(
            _max_abs(ptr1["gate_logit"][:, :t_cut], ptr2["gate_logit"][:, :t_cut]),
            _max_abs(ptr1["target_mass"][:, :t_cut], ptr2["target_mass"][:, :t_cut]),
            _max_abs(ptr1["lift"][:, :t_cut], ptr2["lift"][:, :t_cut]),
            _max_abs(mix1[:, :t_cut], mix2[:, :t_cut]),
        )
        fut_bwd = _max_abs(gh1[:, :t_cut], gh2[:, :t_cut])
        assert fut_fwd == 0.0, f"{label} future forward leakage: {fut_fwd}"
        assert fut_bwd == 0.0, f"{label} future backward leakage: {fut_bwd}"

        # ---- 4B: Cross-BOS leakage check (mutate doc0 [0..19], inspect doc1+doc2 [20..63]) ----
        x_b = x_a.clone()
        y_b = y_a.clone()
        h_b = h_a.clone()
        x_b[:, 1:20] = torch.randint(32, 64, (bsz, 19))  # disjoint tokens in doc0
        y_b[:, 1:20] = torch.randint(32, 64, (bsz, 19))
        h_b[:, :20] = torch.randn(bsz, 20, dim) * 3.0

        ptr3, mix3, base3, gh3 = run_slice(x_a, y_a, h_a, slice(20, seqlen))
        ptr4, mix4, base4, gh4 = run_slice(x_b, y_b, h_b, slice(20, seqlen))

        bos_fwd = max(
            _max_abs(ptr3["gate_logit"][:, 20:], ptr4["gate_logit"][:, 20:]),
            _max_abs(ptr3["target_mass"][:, 20:], ptr4["target_mass"][:, 20:]),
            _max_abs(ptr3["lift"][:, 20:], ptr4["lift"][:, 20:]),
            _max_abs(mix3[:, 20:], mix4[:, 20:]),
        )
        bos_bwd = _max_abs(gh3[:, 20:], gh4[:, 20:])
        bos_doc0_grad = float(gh3[:, :20].abs().max().item())
        assert bos_fwd == 0.0, f"{label} cross-BOS forward leakage: {bos_fwd}"
        assert bos_bwd == 0.0, f"{label} cross-BOS backward leakage: {bos_bwd}"
        assert bos_doc0_grad == 0.0, f"{label} cross-BOS grad leaked into doc0: {bos_doc0_grad}"

        results[f"{label}_future_fwd"] = fut_fwd
        results[f"{label}_future_bwd"] = fut_bwd
        results[f"{label}_bos_fwd"] = bos_fwd
        results[f"{label}_bos_bwd"] = bos_bwd
        results[f"{label}_doc0_grad_leak"] = bos_doc0_grad
        print(
            f"  [{label:11s}] future_fwd={fut_fwd:.1f}, future_bwd={fut_bwd:.1f}, "
            f"bos_fwd={bos_fwd:.1f}, bos_bwd={bos_bwd:.1f}, doc0_grad={bos_doc0_grad:.1f}"
        )

    return results


def test_memory_complexity_proof() -> Dict[str, float]:
    print("\n=== Test 5: Exact O(B * T) Saved-State Complexity Proof (Zero [B,T,T] or [B*T,V]) ===")
    bos_id, missing_id = v11_core.BOS, v11_core.MISSING
    bsz, dim, vocab = 2, 64, 512

    def measure_saved_bytes(mode: str, seqlen: int) -> Tuple[int, int, List[Tuple[int, ...]]]:
        cfg = v11_models.Config(d=dim, ff=128, context=max(seqlen, 128), pointer_dropout=0.0)
        x, y = _make_packed_batch(bsz, seqlen, vocab, bos_id, seed=11)
        p2, p1 = v11_core.history_ids(x, None)
        doc_id = (x == bos_id).cumsum(dim=1, dtype=torch.int32)
        h = torch.randn(bsz, seqlen, dim, requires_grad=True)
        w = torch.randn(vocab, dim, requires_grad=True)

        saved: List[torch.Tensor] = []

        def pack_hook(t: torch.Tensor):
            saved.append(t)
            return t

        def unpack_hook(t: torch.Tensor):
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            if mode == "ref_copydoc":
                _, allowed = v11_core.masks(x, None, None)
                mod = v11_core.CopyDoc(cfg)
                ptr = mod(h, x, p2, p1, allowed, None)
                mix, base, z_pen = v11_core.likelihood(h, w, y, ptr, chunk=32, z_loss=1e-4)
                loss = (mix + z_pen).sum() / (y >= 0).sum().clamp_min(1) + 0.08 * base.sum() / (y >= 0).sum().clamp_min(1)
            elif mode == "flash_copydoc":
                mod = v11_core.CopyDoc(cfg)
                ptr = flash_mod.apply_flash_copydoc(
                    mod, h, x, p2, p1, doc_id=doc_id, y=y,
                    bos_id=bos_id, missing_id=missing_id, block_m=32, block_n=32, use_triton=False,
                )
                out = flash_mod.FusedLinearCopyCE(chunk=32, use_triton=False)(h, w, y, ptr, z_loss=1e-4)
                loss = out["loss"]
            elif mode == "flash_dual":
                mod = v25_arms.DualCopyDoc(cfg)
                ptr = flash_mod.apply_flash_dual_copydoc(
                    mod, h, x, p2, p1, doc_id=doc_id, y=y,
                    bos_id=bos_id, missing_id=missing_id, block_m=32, block_n=32, use_triton=False,
                )
                out = flash_mod.FusedLinearCopyCE(chunk=32, use_triton=False)(h, w, y, ptr, z_loss=1e-4)
                loss = out["loss"]
            elif mode == "flash_likelihood":
                mod = v11_core.CopyDoc(cfg)
                ptr = flash_mod.apply_flash_copydoc(
                    mod, h, x, p2, p1, doc_id=doc_id, y=y,
                    bos_id=bos_id, missing_id=missing_id, block_m=32, block_n=32, use_triton=False,
                )
                mix, base, z_pen = flash_mod.FusedLinearCopyCE(chunk=32, use_triton=False).likelihood(
                    h, w, y, ptr, z_loss=1e-4
                )
                loss = (mix + z_pen).sum() / (y >= 0).sum().clamp_min(1) + 0.08 * base.sum() / (y >= 0).sum().clamp_min(1)
            else:
                raise ValueError(mode)

        # Deduplicate by data_ptr + shape to count distinct saved tensor storage
        seen = set()
        total_bytes = 0
        max_numel = 0
        bad_shapes = []
        for t in saved:
            key = (t.data_ptr(), tuple(t.shape), t.dtype)
            if key in seen:
                continue
            seen.add(key)
            nbytes = t.numel() * t.element_size()
            total_bytes += nbytes
            max_numel = max(max_numel, t.numel())
            # Exclude fixed-size weight tensors [vocab, dim] (which are O(V*D), independent of T)
            is_weight = tuple(t.shape) in ((vocab, dim), (dim, dim), (64, dim), (1, dim + 65), (4, dim))
            if not is_weight:
                if (t.ndim >= 2 and t.shape[-1] == seqlen and t.shape[-2] == seqlen) or (
                    t.ndim >= 2 and t.shape[-1] == vocab and t.shape[0] == bsz * seqlen
                ):
                    bad_shapes.append(tuple(t.shape))

        loss.backward()
        return total_bytes, max_numel, bad_shapes

    # Check zero quadratic or [B*T, V] tensors at T = 96, 192, 384 (distinct from D = 64!)
    metrics: Dict[str, float] = {}
    for mode in ("ref_copydoc", "flash_copydoc", "flash_dual", "flash_likelihood"):
        b1, _, bad1 = measure_saved_bytes(mode, 96)
        b2, _, bad2 = measure_saved_bytes(mode, 192)
        b3, _, bad3 = measure_saved_bytes(mode, 384)
        d1 = b2 - b1
        d2 = b3 - b2
        growth_ratio = d2 / max(d1, 1)
        print(
            f"  [{mode:16s}] T=96:{b1/1024:7.1f} KiB | T=192:{b2/1024:7.1f} KiB | "
            f"T=384:{b3/1024:8.1f} KiB | delta_ratio(384/192)={growth_ratio:.2f}x | bad_shapes={len(bad3)}"
        )
        metrics[f"{mode}_growth_ratio"] = growth_ratio
        metrics[f"{mode}_b384_kib"] = b3 / 1024.0
        if mode != "ref_copydoc":
            assert not bad1 and not bad2 and not bad3, f"Forbidden O(T^2) or O(N*V) tensor saved in {mode}: {bad1}, {bad2}, {bad3}"
            assert 1.95 <= growth_ratio <= 2.05, f"Expected linear O(T) growth (~2.00x) in {mode}, got {growth_ratio:.2f}x"
        else:
            assert bad3, "Reference baseline should save quadratic [B, T, T] tensors"
            assert growth_ratio > 3.5, f"Reference baseline should scale quadratically (>3.5x), got {growth_ratio:.2f}x"

    return metrics


def test_triton_ast_and_hygiene() -> Dict[str, int]:
    print("\n=== Test 6: Triton 3.8 Kernel AST Validation & English/Path Hygiene ===")
    py_path = THIS_DIR / "blackwell_flash_copydoc_ce.py"
    md_path = DOCS_DIR / "blackwell_flash_copydoc_design.md"

    py_src = py_path.read_text(encoding="utf-8")
    md_src = md_path.read_text(encoding="utf-8")

    # 1. Valid Python AST & bytecode compilation
    tree = ast.parse(py_src, filename=str(py_path))
    compile(tree, filename=str(py_path), mode="exec")

    # 2. Verify all expected Triton kernels exist and contain valid tl.* calls
    expected_kernels = {
        "_tl_log1p",
        "_tl_logsigmoid",
        "_tl_logaddexp",
        "_copydoc_fwd_pass1_kernel",
        "_copydoc_fwd_pass2_kernel",
        "_copydoc_bwd_dq_kernel",
        "_copydoc_bwd_termb_dq_kernel",
        "_copydoc_bwd_dkdv_fused_kernel",
        "_fused_ce_mix_bwd_inplace_kernel",
    }
    found_kernels = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            decs = [ast.unparse(d) for d in node.decorator_list]
            if "_triton_jit" in decs:
                tl_calls = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "tl":
                        tl_calls.add(sub.attr)
                found_kernels[node.name] = tl_calls

    missing = expected_kernels - set(found_kernels.keys())
    assert not missing, f"Missing Triton kernels: {missing}"
    for kname, calls in sorted(found_kernels.items()):
        assert len(calls) >= 2, f"Kernel {kname} has suspiciously few tl.* operations: {calls}"
        print(f"  [AST] {kname:34s}: OK ({len(calls)} distinct tl.* ops)")

    # 3. Verify 100% English (zero Cyrillic) and zero local Windows paths in BOTH deliverables
    cyrillic_re = re.compile(r"[\u0400-\u04FF]")
    winpath_re = re.compile(r"(?:[A-Za-z]:\\|[A-Za-z]:/)")
    for label, text in [("blackwell_flash_copydoc_ce.py", py_src), ("blackwell_flash_copydoc_design.md", md_src)]:
        cyr = cyrillic_re.findall(text)
        winp = winpath_re.findall(text)
        assert not cyr, f"Cyrillic characters found in {label}: {cyr[:10]}"
        assert not winp, f"Windows path found in {label}: {winp[:10]}"
        print(f"  [HYGIENE] {label:34s}: 0 Cyrillic, 0 Windows paths")

    return {"triton_kernels_verified": len(found_kernels)}


def main() -> None:
    print(f"PyTorch {torch.__version__} | Device: CPU | HAS_TRITON={flash_mod.HAS_TRITON}")
    r1 = test_copydoc_full_parity()
    r2 = test_dual_copydoc_full_parity()
    r3 = test_edge_cases()
    r4 = test_causal_and_bos_isolation()
    r5 = test_memory_complexity_proof()
    r6 = test_triton_ast_and_hygiene()
    print("\nALL CPU PARITY, LEAKAGE, MEMORY-COMPLEXITY, AND TRITON AST TESTS PASSED!")
    print(
        f"Summary: CopyDoc max_fwd={r1['max_fwd']:.2e} max_bwd={r1['max_bwd']:.2e} | "
        f"DualCopyDoc max_fwd={r2['max_fwd']:.2e} max_bwd={r2['max_bwd']:.2e} | "
        f"Leakage=0.0 | O(T) growth={r5['flash_copydoc_growth_ratio']:.2f}x (ref={r5['ref_copydoc_growth_ratio']:.2f}x) | "
        f"Triton AST kernels={r6['triton_kernels_verified']}"
    )


if __name__ == "__main__":
    main()
