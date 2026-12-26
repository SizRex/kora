"""Blackwell (sm_120) FlashCopyDoc, FlashWitness, and Fused Chunked Linear Copy-CE.

Eliminates both quadratic O(B * T^2) pointer materialization (CopyDoc / N4_DualCopyDoc
+ Witness + target_mass) and O(B * T * V) LM-head logit / checkpoint-replay overhead
with exact forward and backward mathematical parity.

Features:
  - Triton 3.8 kernels (guarded by HAS_TRITON for zero-GPU CPU import & testing)
  - Exact tiled O(B * T)-memory PyTorch reference & custom autograd implementation
  - Unified support for single-head CopyDoc (1x64) and N4_DualCopyDoc (2x32 + recency
    + self_bias + sharpness) with strict 0.0 causal and cross-BOS isolation
  - Zero-recomputation single-pass FusedLinearCopyCE + general FusedChunkedLikelihood
"""

import math
from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except (ImportError, OSError):
    triton = None
    HAS_TRITON = False

    class _DummyTL:
        """Placeholder namespace enabling live Python AST parsing without Triton installed."""

        constexpr = Any

    tl = _DummyTL()


def _triton_jit(fn):
    return triton.jit(fn) if HAS_TRITON else fn


_LN2 = math.log(2.0)
_LN_SHARP_MIN = math.log(1e-6)


# =============================================================================
# 1. O(B * T) Document ID & Tile-Skipping Bound Helpers
# =============================================================================

def extract_doc_id(
    x: torch.Tensor,
    allowed: Any = None,
    *,
    bos_id: int,
) -> torch.Tensor:
    """Return O(B * T) int32 document IDs without materializing a [B, T, T] mask."""
    if allowed is None:
        return (x == bos_id).cumsum(dim=1, dtype=torch.int32).contiguous()
    if hasattr(allowed, "docs"):
        return allowed.docs.to(dtype=torch.int32, device=x.device).contiguous()
    if isinstance(allowed, torch.Tensor):
        if allowed.ndim == 2:
            return allowed.to(dtype=torch.int32, device=x.device).contiguous()
        if allowed.ndim == 3:
            # Recover doc boundaries from sub-diagonal allowed[b, t, t - 1] in O(B * T).
            if x.size(1) <= 1:
                return torch.zeros(x.shape, dtype=torch.int32, device=x.device)
            sub_diag = allowed[:, 1:, :-1].diagonal(dim1=1, dim2=2)
            new_doc = F.pad(~sub_diag, (1, 0), value=False)
            return new_doc.cumsum(dim=1, dtype=torch.int32).contiguous()
    return (x == bos_id).cumsum(dim=1, dtype=torch.int32).contiguous()


def compute_doc_bounds(doc_id: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token [doc_start, doc_end] inclusive spans in O(B * T) time & memory."""
    bsz, seqlen = doc_id.shape
    pos = torch.arange(seqlen, device=doc_id.device, dtype=torch.int32)[None, :].expand(bsz, seqlen)
    if seqlen <= 1:
        return pos.contiguous(), pos.contiguous()
    is_start = F.pad(doc_id[:, 1:] != doc_id[:, :-1], (1, 0), value=True)
    doc_start = torch.where(is_start, pos, torch.zeros_like(pos)).cummax(dim=1).values
    is_end = F.pad(doc_id[:, :-1] != doc_id[:, 1:], (0, 1), value=True)
    rev_pos = (seqlen - 1) - pos.flip(1)
    rev_is_end = is_end.flip(1)
    rev_start = torch.where(rev_is_end, rev_pos, torch.zeros_like(rev_pos)).cummax(dim=1).values
    doc_end = ((seqlen - 1) - rev_start).flip(1)
    return doc_start.contiguous(), doc_end.contiguous()


# =============================================================================
# 2. Triton 3.8 Numerics Helpers & Kernels (FlashCopyDoc + FlashWitness + CE)
# =============================================================================

@_triton_jit
def _tl_log1p(x):
    """Accurate 1-ULP log(1 + x) for x >= 0 using Kahan's identity (pure Triton)."""
    u = 1.0 + x
    return tl.where(u == 1.0, x, tl.log(u) * (x / (u - 1.0)))


@_triton_jit
def _tl_logsigmoid(x):
    """Overflow- and underflow-free log(sigmoid(x)) for all real x."""
    return tl.where(
        x >= 0.0,
        -_tl_log1p(tl.exp(-x)),
        x - _tl_log1p(tl.exp(x)),
    )


@_triton_jit
def _tl_logaddexp(a, b):
    """Stable log(exp(a) + exp(b)) handling -inf branches without NaNs."""
    m = tl.maximum(a, b)
    neg_inf = m == -float("inf")
    diff = tl.where(neg_inf, 0.0, tl.abs(a - b))
    return tl.where(neg_inf, -float("inf"), m + _tl_log1p(tl.exp(-diff)))


@_triton_jit
def _copydoc_fwd_pass1_kernel(
    Q_ptr,
    K_ptr,
    scale_ptr,
    beta1_ptr,
    beta2_ptr,
    rec_ptr,
    self_ptr,
    x_ptr,
    prev_ptr,
    src_ptr,
    p1_ptr,
    p2_ptr,
    doc_id_ptr,
    doc_start_ptr,
    L0_ptr,
    n_legal_ptr,
    present_ptr,
    stride_q_bh,
    stride_q_t,
    stride_q_d,
    stride_k_bh,
    stride_k_t,
    stride_k_d,
    stride_r_bh,
    stride_r_t,
    stride_id_b,
    stride_id_t,
    stride_l_bh,
    stride_l_t,
    H: tl.constexpr,
    T,
    BOS_ID: tl.constexpr,
    MISSING_ID: tl.constexpr,
    HAS_DUAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Pass 1: Stream tiled S_0 to compute O(B * H * T) base LSE L_0 and legal row counts."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    t0 = pid_m * BLOCK_M
    offs_m = t0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < T

    q_ptrs = Q_ptr + pid_bh * stride_q_bh + offs_m[:, None] * stride_q_t + offs_d[None, :] * stride_q_d
    q_tile = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)

    id_base = b * stride_id_b
    x_q = tl.load(x_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=BOS_ID)
    prev_q = tl.load(prev_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=MISSING_ID)
    doc_q = tl.load(doc_id_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=-1)
    q_valid = mask_m & (x_q != BOS_ID)

    gamma = tl.load(scale_ptr + h).to(tl.float32)
    b1 = tl.load(beta1_ptr + h).to(tl.float32)
    b2 = tl.load(beta2_ptr + h).to(tl.float32)

    if HAS_DUAL:
        rec_q = tl.load(rec_ptr + pid_bh * stride_r_bh + offs_m * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
        self_q = tl.load(self_ptr + pid_bh * stride_r_bh + offs_m * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
    else:
        rec_q = tl.zeros((BLOCK_M,), dtype=tl.float32)
        self_q = tl.zeros((BLOCK_M,), dtype=tl.float32)

    t0_clamped = tl.minimum(t0, T - 1)
    s_min = tl.load(doc_start_ptr + id_base + t0_clamped * stride_id_t)
    s_start = (s_min // BLOCK_N) * BLOCK_N
    s_end = tl.minimum(t0 + BLOCK_M, T)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    cnt_i = tl.zeros((BLOCK_M,), dtype=tl.int32)

    for s0 in range(s_start, s_end, BLOCK_N):
        offs_n = s0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T

        k_ptrs = K_ptr + pid_bh * stride_k_bh + offs_n[:, None] * stride_k_t + offs_d[None, :] * stride_k_d
        k_tile = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)

        src_k = tl.load(src_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=BOS_ID)
        p1_k = tl.load(p1_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=MISSING_ID)
        p2_k = tl.load(p2_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=MISSING_ID)
        doc_k = tl.load(doc_id_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=-2)

        k_valid = mask_n & (src_k != BOS_ID) & (src_k != MISSING_ID) & (p1_k != MISSING_ID)
        legal = (
            (offs_n[None, :] <= offs_m[:, None])
            & (doc_q[:, None] == doc_k[None, :])
            & q_valid[:, None]
            & k_valid[None, :]
        )
        p1_valid = (p1_k != BOS_ID) & (p1_k != MISSING_ID)
        same = (x_q[:, None] == p1_k[None, :]) & p1_valid[None, :]
        two = same & (prev_q[:, None] == p2_k[None, :]) & (p2_k[None, :] != MISSING_ID)

        s0_tile = tl.dot(q_tile, tl.trans(k_tile), input_precision="tf32") * gamma
        s0_tile += b1 * same.to(tl.float32) + b2 * two.to(tl.float32)
        if HAS_DUAL:
            dist = tl.maximum(offs_m[:, None] - offs_n[None, :], 0).to(tl.float32)
            log_dist = _tl_log1p(dist)
            is_self = (offs_m[:, None] == offs_n[None, :]).to(tl.float32)
            s0_tile += rec_q[:, None] * log_dist + self_q[:, None] * is_self

        s0_masked = tl.where(legal, s0_tile, -float("inf"))
        m_tile = tl.max(s0_masked, axis=1)
        m_new = tl.maximum(m_i, m_tile)
        has_prev = m_i > -float("inf")
        alpha_s = tl.where(has_prev, tl.exp(tl.where(has_prev, m_i - m_new, 0.0)), 0.0)
        p_tile = tl.where(legal, tl.exp(tl.where(legal, s0_tile - m_new[:, None], -1e9)), 0.0)
        l_i = l_i * alpha_s + tl.sum(p_tile, axis=1)
        cnt_i = cnt_i + tl.sum(legal.to(tl.int32), axis=1)
        m_i = m_new

    pres = cnt_i > 0
    lse0 = tl.where(pres, m_i + tl.log(tl.where(pres, l_i, 1.0)), -float("inf"))
    tl.store(L0_ptr + pid_bh * stride_l_bh + offs_m * stride_l_t, lse0, mask=mask_m)
    if h == 0:
        n_val = tl.maximum(cnt_i.to(tl.float32) - 1.0, 0.0)
        tl.store(n_legal_ptr + id_base + offs_m * stride_id_t, n_val, mask=mask_m)
        tl.store(present_ptr + id_base + offs_m * stride_id_t, pres.to(tl.int8), mask=mask_m)


@_triton_jit
def _copydoc_fwd_pass2_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    scale_ptr,
    beta1_ptr,
    beta2_ptr,
    credit_ptr,
    rec_ptr,
    self_ptr,
    x_ptr,
    prev_ptr,
    src_ptr,
    p1_ptr,
    p2_ptr,
    doc_id_ptr,
    doc_start_ptr,
    y_ptr,
    L0_ptr,
    n_legal_ptr,
    ctx_ptr,
    L1_ptr,
    peak_ptr,
    sharp_ptr,
    lift_ptr,
    mass_ptr,
    R_t_ptr,
    raw_lift_ptr,
    argmax_ptr,
    max_cnt_ptr,
    stride_q_bh,
    stride_q_t,
    stride_q_d,
    stride_k_bh,
    stride_k_t,
    stride_k_d,
    stride_v_bh,
    stride_v_t,
    stride_v_d,
    stride_r_bh,
    stride_r_t,
    stride_id_b,
    stride_id_t,
    stride_l_bh,
    stride_l_t,
    H: tl.constexpr,
    T,
    BOS_ID: tl.constexpr,
    MISSING_ID: tl.constexpr,
    HAS_WITNESS: tl.constexpr,
    HAS_DUAL: tl.constexpr,
    HAS_Y: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    """Pass 2: Online softmax over Witness-adjusted S_1 with fused target_mass, peak, sharp."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    t0 = pid_m * BLOCK_M
    offs_m = t0 + tl.arange(0, BLOCK_M)
    offs_m_prev = tl.maximum(offs_m - 1, 0)
    offs_d = tl.arange(0, BLOCK_D)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = offs_m < T

    q_ptrs = Q_ptr + pid_bh * stride_q_bh + offs_m[:, None] * stride_q_t + offs_d[None, :] * stride_q_d
    q_tile = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)

    id_base = b * stride_id_b
    x_q = tl.load(x_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=BOS_ID)
    prev_q = tl.load(prev_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=MISSING_ID)
    doc_q = tl.load(doc_id_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=-1)
    q_valid = mask_m & (x_q != BOS_ID)

    if HAS_Y:
        y_q = tl.load(y_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=-100)
    else:
        y_q = tl.full((BLOCK_M,), -100, dtype=tl.int32)

    gamma = tl.load(scale_ptr + h).to(tl.float32)
    b1 = tl.load(beta1_ptr + h).to(tl.float32)
    b2 = tl.load(beta2_ptr + h).to(tl.float32)

    if HAS_DUAL:
        rec_q = tl.load(rec_ptr + pid_bh * stride_r_bh + offs_m * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
        self_q = tl.load(self_ptr + pid_bh * stride_r_bh + offs_m * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
    else:
        rec_q = tl.zeros((BLOCK_M,), dtype=tl.float32)
        self_q = tl.zeros((BLOCK_M,), dtype=tl.float32)

    if HAS_WITNESS:
        credit_h = tl.load(credit_ptr + h).to(tl.float32)
        q_prev_ptrs = Q_ptr + pid_bh * stride_q_bh + offs_m_prev[:, None] * stride_q_t + offs_d[None, :] * stride_q_d
        q_prev_tile = tl.load(q_prev_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        x_qp = tl.load(x_ptr + id_base + offs_m_prev * stride_id_t, mask=mask_m, other=BOS_ID)
        prev_qp = tl.load(prev_ptr + id_base + offs_m_prev * stride_id_t, mask=mask_m, other=MISSING_ID)
        doc_qp = tl.load(doc_id_ptr + id_base + offs_m_prev * stride_id_t, mask=mask_m, other=-1)
        qp_valid = mask_m & (offs_m >= 1) & (x_qp != BOS_ID)
        l0_prev = tl.load(L0_ptr + pid_bh * stride_l_bh + offs_m_prev * stride_l_t, mask=mask_m, other=0.0).to(tl.float32)
        l0_prev_safe = tl.where(l0_prev > -float("inf"), l0_prev, 0.0)
        n_q = tl.load(n_legal_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=0.0).to(tl.float32)
        if HAS_DUAL:
            rec_qp = tl.load(rec_ptr + pid_bh * stride_r_bh + offs_m_prev * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
            self_qp = tl.load(self_ptr + pid_bh * stride_r_bh + offs_m_prev * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
        else:
            rec_qp = tl.zeros((BLOCK_M,), dtype=tl.float32)
            self_qp = tl.zeros((BLOCK_M,), dtype=tl.float32)
    else:
        credit_h = 0.0

    t0_clamped = tl.minimum(t0, T - 1)
    s_min = tl.load(doc_start_ptr + id_base + t0_clamped * stride_id_t)
    s_start = (s_min // BLOCK_N) * BLOCK_N
    s_end = tl.minimum(t0 + BLOCK_M, T)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_v = tl.zeros((BLOCK_M, BLOCK_DV), dtype=tl.float32)
    acc_mass = tl.zeros((BLOCK_M,), dtype=tl.float32)
    r_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    h_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    max_cnt = tl.zeros((BLOCK_M,), dtype=tl.int32)
    argmax_idx = tl.full((BLOCK_M,), -1, dtype=tl.int32)

    for s0 in range(s_start, s_end, BLOCK_N):
        offs_n = s0 + tl.arange(0, BLOCK_N)
        offs_n_prev = tl.maximum(offs_n - 1, 0)
        mask_n = offs_n < T

        k_ptrs = K_ptr + pid_bh * stride_k_bh + offs_n[:, None] * stride_k_t + offs_d[None, :] * stride_k_d
        v_ptrs = V_ptr + pid_bh * stride_v_bh + offs_n[:, None] * stride_v_t + offs_dv[None, :] * stride_v_d
        k_tile = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
        v_tile = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)

        src_k = tl.load(src_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=BOS_ID)
        p1_k = tl.load(p1_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=MISSING_ID)
        p2_k = tl.load(p2_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=MISSING_ID)
        doc_k = tl.load(doc_id_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=-2)

        k_valid = mask_n & (src_k != BOS_ID) & (src_k != MISSING_ID) & (p1_k != MISSING_ID)
        legal = (
            (offs_n[None, :] <= offs_m[:, None])
            & (doc_q[:, None] == doc_k[None, :])
            & q_valid[:, None]
            & k_valid[None, :]
        )
        p1_valid = (p1_k != BOS_ID) & (p1_k != MISSING_ID)
        same = (x_q[:, None] == p1_k[None, :]) & p1_valid[None, :]
        two = same & (prev_q[:, None] == p2_k[None, :]) & (p2_k[None, :] != MISSING_ID)

        s1_tile = tl.dot(q_tile, tl.trans(k_tile), input_precision="tf32") * gamma
        s1_tile += b1 * same.to(tl.float32) + b2 * two.to(tl.float32)
        if HAS_DUAL:
            dist = tl.maximum(offs_m[:, None] - offs_n[None, :], 0).to(tl.float32)
            log_dist = _tl_log1p(dist)
            is_self = (offs_m[:, None] == offs_n[None, :]).to(tl.float32)
            s1_tile += rec_q[:, None] * log_dist + self_q[:, None] * is_self

        if HAS_WITNESS:
            hit = legal & same & (p2_k[None, :] != MISSING_ID)
            kp_ptrs = K_ptr + pid_bh * stride_k_bh + offs_n_prev[:, None] * stride_k_t + offs_d[None, :] * stride_k_d
            kp_tile = tl.load(kp_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            src_kp = tl.load(src_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=BOS_ID)
            p1_kp = tl.load(p1_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=MISSING_ID)
            p2_kp = tl.load(p2_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=MISSING_ID)
            doc_kp = tl.load(doc_id_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=-2)

            kp_valid = mask_n & (offs_n >= 1) & (src_kp != BOS_ID) & (src_kp != MISSING_ID) & (p1_kp != MISSING_ID)
            legal_prev = (
                (offs_n_prev[None, :] <= offs_m_prev[:, None])
                & (doc_qp[:, None] == doc_kp[None, :])
                & qp_valid[:, None]
                & kp_valid[None, :]
            )
            p1_kp_valid = (p1_kp != BOS_ID) & (p1_kp != MISSING_ID)
            same_p = (x_qp[:, None] == p1_kp[None, :]) & p1_kp_valid[None, :]
            two_p = same_p & (prev_qp[:, None] == p2_kp[None, :]) & (p2_kp[None, :] != MISSING_ID)

            s0_prev = tl.dot(q_prev_tile, tl.trans(kp_tile), input_precision="tf32") * gamma
            s0_prev += b1 * same_p.to(tl.float32) + b2 * two_p.to(tl.float32)
            if HAS_DUAL:
                s0_prev += rec_qp[:, None] * log_dist + self_qp[:, None] * is_self

            diag = tl.where(
                legal_prev,
                tl.exp(tl.where(legal_prev, s0_prev - l0_prev_safe[:, None], -1e9)),
                0.0,
            )
            ratio = n_q[:, None] * diag
            raw_loc = _tl_log1p(ratio) - 0.6931471805599453
            local_w = tl.where(hit, tl.minimum(raw_loc, 3.0), 0.0)
            s1_tile = s1_tile + credit_h * local_w
            r_sum = r_sum + tl.sum(tl.where(hit, ratio, 0.0), axis=1)
            h_sum = h_sum + tl.sum(hit.to(tl.float32), axis=1)

        s1_masked = tl.where(legal, s1_tile, -float("inf"))
        m_tile = tl.max(s1_masked, axis=1)
        tile_has = m_tile > -float("inf")
        m_new = tl.maximum(m_i, m_tile)

        improved = tile_has & (m_tile > m_i)
        tied = tile_has & (m_tile == m_i)
        eq_new = tl.sum((legal & (s1_tile == m_new[:, None])).to(tl.int32), axis=1)
        first_col = tl.min(tl.where(legal & (s1_tile == m_tile[:, None]), offs_n[None, :], 2147483647), axis=1)
        max_cnt = tl.where(improved, eq_new, tl.where(tied, max_cnt + eq_new, max_cnt))
        argmax_idx = tl.where(improved, first_col, argmax_idx)

        has_prev = m_i > -float("inf")
        alpha_s = tl.where(has_prev, tl.exp(tl.where(has_prev, m_i - m_new, 0.0)), 0.0)
        p_tile = tl.where(legal, tl.exp(tl.where(legal, s1_tile - m_new[:, None], -1e9)), 0.0)
        l_i = l_i * alpha_s + tl.sum(p_tile, axis=1)
        acc_v = acc_v * alpha_s[:, None] + tl.dot(p_tile, v_tile, input_precision="tf32")
        if HAS_Y:
            match_y = legal & (src_k[None, :] == y_q[:, None])
            acc_mass = acc_mass * alpha_s + tl.sum(tl.where(match_y, p_tile, 0.0), axis=1)
        m_i = m_new

    pres = m_i > -float("inf")
    inv_l = tl.where(pres, 1.0 / tl.where(pres, l_i, 1.0), 0.0)
    ctx_out = acc_v * inv_l[:, None]
    lse1 = tl.where(pres, m_i + tl.log(tl.where(pres, l_i, 1.0)), -float("inf"))
    peak_out = tl.where(pres, m_i, 0.0)
    sharp_raw = tl.maximum(peak_out - tl.where(pres, lse1, 0.0), -13.815510557964274)
    sharp_out = tl.where(pres, sharp_raw, 0.0)
    mass_out = tl.where(pres, acc_mass * inv_l, 0.0)

    if HAS_WITNESS:
        raw_lift = _tl_log1p(r_sum) - _tl_log1p(h_sum)
        lift_out = tl.minimum(tl.maximum(raw_lift, -3.0), 3.0)
    else:
        raw_lift = tl.zeros((BLOCK_M,), dtype=tl.float32)
        lift_out = tl.zeros((BLOCK_M,), dtype=tl.float32)

    ctx_ptrs = ctx_ptr + pid_bh * stride_v_bh + offs_m[:, None] * stride_v_t + offs_dv[None, :] * stride_v_d
    tl.store(ctx_ptrs, ctx_out, mask=mask_m[:, None])
    l_off = pid_bh * stride_l_bh + offs_m * stride_l_t
    tl.store(L1_ptr + l_off, lse1, mask=mask_m)
    tl.store(peak_ptr + l_off, peak_out, mask=mask_m)
    tl.store(sharp_ptr + l_off, sharp_out, mask=mask_m)
    tl.store(lift_ptr + l_off, lift_out, mask=mask_m)
    tl.store(mass_ptr + l_off, mass_out, mask=mask_m)
    tl.store(R_t_ptr + l_off, r_sum, mask=mask_m)
    tl.store(raw_lift_ptr + l_off, raw_lift, mask=mask_m)
    tl.store(argmax_ptr + l_off, argmax_idx, mask=mask_m)
    tl.store(max_cnt_ptr + l_off, max_cnt, mask=mask_m)


@_triton_jit
def _copydoc_bwd_dq_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    g_ctx_ptr,
    D1_eff_ptr,
    g_peak_eff_ptr,
    g_mass_ptr,
    g_lift_eff_ptr,
    scale_ptr,
    beta1_ptr,
    beta2_ptr,
    credit_ptr,
    rec_ptr,
    self_ptr,
    x_ptr,
    prev_ptr,
    src_ptr,
    p1_ptr,
    p2_ptr,
    doc_id_ptr,
    doc_start_ptr,
    y_ptr,
    L0_ptr,
    L1_ptr,
    n_legal_ptr,
    R_t_ptr,
    peak_ptr,
    argmax_ptr,
    max_cnt_ptr,
    dQ_ptr,
    D0_ptr,
    d_credit_ptr,
    d_beta1_ptr,
    d_beta2_ptr,
    d_rec_ptr,
    d_self_ptr,
    stride_q_bh,
    stride_q_t,
    stride_q_d,
    stride_k_bh,
    stride_k_t,
    stride_k_d,
    stride_v_bh,
    stride_v_t,
    stride_v_d,
    stride_r_bh,
    stride_r_t,
    stride_id_b,
    stride_id_t,
    stride_l_bh,
    stride_l_t,
    H: tl.constexpr,
    T,
    BOS_ID: tl.constexpr,
    MISSING_ID: tl.constexpr,
    HAS_WITNESS: tl.constexpr,
    HAS_DUAL: tl.constexpr,
    HAS_Y: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    """Backward Pass 1 (Query-outer): dQ (direct + Witness Term A), D_0, d_credit, d_beta, d_rec/self."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    t0 = pid_m * BLOCK_M
    offs_m = t0 + tl.arange(0, BLOCK_M)
    offs_m_prev = tl.maximum(offs_m - 1, 0)
    offs_d = tl.arange(0, BLOCK_D)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = offs_m < T
    id_base = b * stride_id_b
    l_off = pid_bh * stride_l_bh + offs_m * stride_l_t

    q_tile = tl.load(Q_ptr + pid_bh * stride_q_bh + offs_m[:, None] * stride_q_t + offs_d[None, :] * stride_q_d, mask=mask_m[:, None], other=0.0).to(tl.float32)
    g_ctx_tile = tl.load(g_ctx_ptr + pid_bh * stride_v_bh + offs_m[:, None] * stride_v_t + offs_dv[None, :] * stride_v_d, mask=mask_m[:, None], other=0.0).to(tl.float32)

    x_q = tl.load(x_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=BOS_ID)
    prev_q = tl.load(prev_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=MISSING_ID)
    doc_q = tl.load(doc_id_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=-1)
    q_valid = mask_m & (x_q != BOS_ID)
    y_q = tl.load(y_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=-100) if HAS_Y else tl.full((BLOCK_M,), -100, dtype=tl.int32)

    l1_q = tl.load(L1_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
    l1_safe = tl.where(l1_q > -float("inf"), l1_q, 0.0)
    d1_eff = tl.load(D1_eff_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
    g_peak_eff = tl.load(g_peak_eff_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
    g_mass_q = tl.load(g_mass_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
    peak_q = tl.load(peak_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
    argmax_q = tl.load(argmax_ptr + l_off, mask=mask_m, other=-1)
    max_cnt_q = tl.load(max_cnt_ptr + l_off, mask=mask_m, other=1)
    peak_grad_unit = g_peak_eff / tl.maximum(max_cnt_q.to(tl.float32), 1.0)

    gamma = tl.load(scale_ptr + h).to(tl.float32)
    b1 = tl.load(beta1_ptr + h).to(tl.float32)
    b2 = tl.load(beta2_ptr + h).to(tl.float32)

    if HAS_DUAL:
        rec_q = tl.load(rec_ptr + pid_bh * stride_r_bh + offs_m * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
        self_q = tl.load(self_ptr + pid_bh * stride_r_bh + offs_m * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
    else:
        rec_q = tl.zeros((BLOCK_M,), dtype=tl.float32)
        self_q = tl.zeros((BLOCK_M,), dtype=tl.float32)

    if HAS_WITNESS:
        credit_h = tl.load(credit_ptr + h).to(tl.float32)
        q_prev_tile = tl.load(Q_ptr + pid_bh * stride_q_bh + offs_m_prev[:, None] * stride_q_t + offs_d[None, :] * stride_q_d, mask=mask_m[:, None], other=0.0).to(tl.float32)
        x_qp = tl.load(x_ptr + id_base + offs_m_prev * stride_id_t, mask=mask_m, other=BOS_ID)
        prev_qp = tl.load(prev_ptr + id_base + offs_m_prev * stride_id_t, mask=mask_m, other=MISSING_ID)
        doc_qp = tl.load(doc_id_ptr + id_base + offs_m_prev * stride_id_t, mask=mask_m, other=-1)
        qp_valid = mask_m & (offs_m >= 1) & (x_qp != BOS_ID)
        l0_prev = tl.load(L0_ptr + pid_bh * stride_l_bh + offs_m_prev * stride_l_t, mask=mask_m, other=0.0).to(tl.float32)
        l0_prev_safe = tl.where(l0_prev > -float("inf"), l0_prev, 0.0)
        n_q = tl.load(n_legal_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=0.0).to(tl.float32)
        r_t_q = tl.load(R_t_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
        g_lift_eff = tl.load(g_lift_eff_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
        lift_term_q = g_lift_eff / (1.0 + r_t_q)
        if HAS_DUAL:
            rec_qp = tl.load(rec_ptr + pid_bh * stride_r_bh + offs_m_prev * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
            self_qp = tl.load(self_ptr + pid_bh * stride_r_bh + offs_m_prev * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
        else:
            rec_qp = tl.zeros((BLOCK_M,), dtype=tl.float32)
            self_qp = tl.zeros((BLOCK_M,), dtype=tl.float32)
    else:
        credit_h = 0.0

    t0_clamped = tl.minimum(t0, T - 1)
    s_min = tl.load(doc_start_ptr + id_base + t0_clamped * stride_id_t)
    s_start = (s_min // BLOCK_N) * BLOCK_N
    s_end = tl.minimum(t0 + BLOCK_M, T)

    acc_dq = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    acc_dq_prev = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    acc_d0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_drec = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_dself = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_drec_prev = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_dself_prev = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_dcredit = 0.0
    acc_db1 = 0.0
    acc_db2 = 0.0

    for s0 in range(s_start, s_end, BLOCK_N):
        offs_n = s0 + tl.arange(0, BLOCK_N)
        offs_n_prev = tl.maximum(offs_n - 1, 0)
        mask_n = offs_n < T

        k_tile = tl.load(K_ptr + pid_bh * stride_k_bh + offs_n[:, None] * stride_k_t + offs_d[None, :] * stride_k_d, mask=mask_n[:, None], other=0.0).to(tl.float32)
        v_tile = tl.load(V_ptr + pid_bh * stride_v_bh + offs_n[:, None] * stride_v_t + offs_dv[None, :] * stride_v_d, mask=mask_n[:, None], other=0.0).to(tl.float32)

        src_k = tl.load(src_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=BOS_ID)
        p1_k = tl.load(p1_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=MISSING_ID)
        p2_k = tl.load(p2_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=MISSING_ID)
        doc_k = tl.load(doc_id_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=-2)

        k_valid = mask_n & (src_k != BOS_ID) & (src_k != MISSING_ID) & (p1_k != MISSING_ID)
        legal = (
            (offs_n[None, :] <= offs_m[:, None])
            & (doc_q[:, None] == doc_k[None, :])
            & q_valid[:, None]
            & k_valid[None, :]
        )
        p1_valid = (p1_k != BOS_ID) & (p1_k != MISSING_ID)
        same = (x_q[:, None] == p1_k[None, :]) & p1_valid[None, :]
        two = same & (prev_q[:, None] == p2_k[None, :]) & (p2_k[None, :] != MISSING_ID)

        s1_tile = tl.dot(q_tile, tl.trans(k_tile), input_precision="tf32") * gamma
        s1_tile += b1 * same.to(tl.float32) + b2 * two.to(tl.float32)
        if HAS_DUAL:
            dist = tl.maximum(offs_m[:, None] - offs_n[None, :], 0).to(tl.float32)
            log_dist = _tl_log1p(dist)
            is_self = (offs_m[:, None] == offs_n[None, :]).to(tl.float32)
            s1_tile += rec_q[:, None] * log_dist + self_q[:, None] * is_self

        if HAS_WITNESS:
            hit = legal & same & (p2_k[None, :] != MISSING_ID)
            kp_tile = tl.load(K_ptr + pid_bh * stride_k_bh + offs_n_prev[:, None] * stride_k_t + offs_d[None, :] * stride_k_d, mask=mask_n[:, None], other=0.0).to(tl.float32)
            src_kp = tl.load(src_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=BOS_ID)
            p1_kp = tl.load(p1_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=MISSING_ID)
            p2_kp = tl.load(p2_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=MISSING_ID)
            doc_kp = tl.load(doc_id_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=-2)

            kp_valid = mask_n & (offs_n >= 1) & (src_kp != BOS_ID) & (src_kp != MISSING_ID) & (p1_kp != MISSING_ID)
            legal_prev = (
                (offs_n_prev[None, :] <= offs_m_prev[:, None])
                & (doc_qp[:, None] == doc_kp[None, :])
                & qp_valid[:, None]
                & kp_valid[None, :]
            )
            p1_kp_valid = (p1_kp != BOS_ID) & (p1_kp != MISSING_ID)
            same_p = (x_qp[:, None] == p1_kp[None, :]) & p1_kp_valid[None, :]
            two_p = same_p & (prev_qp[:, None] == p2_kp[None, :]) & (p2_kp[None, :] != MISSING_ID)

            s0_prev = tl.dot(q_prev_tile, tl.trans(kp_tile), input_precision="tf32") * gamma
            s0_prev += b1 * same_p.to(tl.float32) + b2 * two_p.to(tl.float32)
            if HAS_DUAL:
                s0_prev += rec_qp[:, None] * log_dist + self_qp[:, None] * is_self

            diag = tl.where(
                legal_prev,
                tl.exp(tl.where(legal_prev, s0_prev - l0_prev_safe[:, None], -1e9)),
                0.0,
            )
            ratio = n_q[:, None] * diag
            raw_loc = _tl_log1p(ratio) - 0.6931471805599453
            a_loc = hit & (raw_loc <= 3.0)
            local_w = tl.where(hit, tl.minimum(raw_loc, 3.0), 0.0)
            s1_tile = s1_tile + credit_h * local_w

        alpha = tl.where(legal, tl.exp(tl.where(legal, s1_tile - l1_safe[:, None], -1e9)), 0.0)
        da = tl.dot(g_ctx_tile, tl.trans(v_tile), input_precision="tf32")
        if HAS_Y:
            match_y = legal & (src_k[None, :] == y_q[:, None])
            da = da + tl.where(match_y, g_mass_q[:, None], 0.0)
        ds1 = alpha * (da - d1_eff[:, None])

        is_unique = max_cnt_q[:, None] == 1
        is_max = tl.where(is_unique, offs_n[None, :] == argmax_q[:, None], legal & (s1_tile == peak_q[:, None]))
        ds1 = ds1 + tl.where(legal & is_max, peak_grad_unit[:, None], 0.0)

        acc_dq = acc_dq + tl.dot(ds1, k_tile, input_precision="tf32")
        acc_db1 = acc_db1 + tl.sum(tl.where(same, ds1, 0.0))
        acc_db2 = acc_db2 + tl.sum(tl.where(two, ds1, 0.0))
        if HAS_DUAL:
            acc_drec = acc_drec + tl.sum(ds1 * log_dist, axis=1)
            acc_dself = acc_dself + tl.sum(ds1 * is_self, axis=1)

        if HAS_WITNESS:
            acc_dcredit = acc_dcredit + tl.sum(ds1 * local_w)
            d_ratio = tl.where(a_loc, ds1 * credit_h / (1.0 + ratio), 0.0) + tl.where(hit, lift_term_q[:, None], 0.0)
            d_diag = n_q[:, None] * d_ratio
            w_a = diag * d_diag
            acc_d0 = acc_d0 + tl.sum(w_a, axis=1)
            acc_dq_prev = acc_dq_prev + tl.dot(w_a, kp_tile, input_precision="tf32")
            acc_db1 = acc_db1 + tl.sum(tl.where(same_p, w_a, 0.0))
            acc_db2 = acc_db2 + tl.sum(tl.where(two_p, w_a, 0.0))
            if HAS_DUAL:
                acc_drec_prev = acc_drec_prev + tl.sum(w_a * log_dist, axis=1)
                acc_dself_prev = acc_dself_prev + tl.sum(w_a * is_self, axis=1)

    dq_ptrs = dQ_ptr + pid_bh * stride_q_bh + offs_m[:, None] * stride_q_t + offs_d[None, :] * stride_q_d
    tl.atomic_add(dq_ptrs, acc_dq, mask=mask_m[:, None])
    tl.atomic_add(d_beta1_ptr + h, acc_db1)
    tl.atomic_add(d_beta2_ptr + h, acc_db2)
    if HAS_DUAL:
        r_off = pid_bh * stride_r_bh + offs_m * stride_r_t
        tl.atomic_add(d_rec_ptr + r_off, acc_drec, mask=mask_m)
        tl.atomic_add(d_self_ptr + r_off, acc_dself, mask=mask_m)

    if HAS_WITNESS:
        mask_mp = mask_m & (offs_m >= 1)
        tl.store(D0_ptr + pid_bh * stride_l_bh + offs_m_prev * stride_l_t, acc_d0, mask=mask_mp)
        dq_prev_ptrs = dQ_ptr + pid_bh * stride_q_bh + offs_m_prev[:, None] * stride_q_t + offs_d[None, :] * stride_q_d
        tl.atomic_add(dq_prev_ptrs, acc_dq_prev, mask=mask_mp[:, None])
        tl.atomic_add(d_credit_ptr + h, acc_dcredit)
        if HAS_DUAL:
            rp_off = pid_bh * stride_r_bh + offs_m_prev * stride_r_t
            tl.atomic_add(d_rec_ptr + rp_off, acc_drec_prev, mask=mask_mp)
            tl.atomic_add(d_self_ptr + rp_off, acc_dself_prev, mask=mask_mp)


@_triton_jit
def _copydoc_bwd_termb_dq_kernel(
    Q_ptr,
    K_ptr,
    D0_ptr,
    L0_ptr,
    scale_ptr,
    beta1_ptr,
    beta2_ptr,
    rec_ptr,
    self_ptr,
    x_ptr,
    prev_ptr,
    src_ptr,
    p1_ptr,
    p2_ptr,
    doc_id_ptr,
    doc_start_ptr,
    dQ_ptr,
    d_beta1_ptr,
    d_beta2_ptr,
    d_rec_ptr,
    d_self_ptr,
    stride_q_bh,
    stride_q_t,
    stride_q_d,
    stride_k_bh,
    stride_k_t,
    stride_k_d,
    stride_r_bh,
    stride_r_t,
    stride_id_b,
    stride_id_t,
    stride_l_bh,
    stride_l_t,
    H: tl.constexpr,
    T,
    BOS_ID: tl.constexpr,
    MISSING_ID: tl.constexpr,
    HAS_DUAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Backward Pass 2 (Lightweight S_0-only): Witness Term B (-D_0[t] * raw[t, s]) for dQ & params."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    t0 = pid_m * BLOCK_M
    offs_m = t0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < T
    l_off = pid_bh * stride_l_bh + offs_m * stride_l_t

    d0_q = tl.load(D0_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
    if tl.max(tl.abs(d0_q), axis=0) == 0.0:
        return

    id_base = b * stride_id_b
    q_tile = tl.load(Q_ptr + pid_bh * stride_q_bh + offs_m[:, None] * stride_q_t + offs_d[None, :] * stride_q_d, mask=mask_m[:, None], other=0.0).to(tl.float32)
    x_q = tl.load(x_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=BOS_ID)
    prev_q = tl.load(prev_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=MISSING_ID)
    doc_q = tl.load(doc_id_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=-1)
    q_valid = mask_m & (x_q != BOS_ID)

    l0_q = tl.load(L0_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
    l0_safe = tl.where(l0_q > -float("inf"), l0_q, 0.0)
    gamma = tl.load(scale_ptr + h).to(tl.float32)
    b1 = tl.load(beta1_ptr + h).to(tl.float32)
    b2 = tl.load(beta2_ptr + h).to(tl.float32)

    if HAS_DUAL:
        rec_q = tl.load(rec_ptr + pid_bh * stride_r_bh + offs_m * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
        self_q = tl.load(self_ptr + pid_bh * stride_r_bh + offs_m * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
    else:
        rec_q = tl.zeros((BLOCK_M,), dtype=tl.float32)
        self_q = tl.zeros((BLOCK_M,), dtype=tl.float32)

    t0_clamped = tl.minimum(t0, T - 1)
    s_min = tl.load(doc_start_ptr + id_base + t0_clamped * stride_id_t)
    s_start = (s_min // BLOCK_N) * BLOCK_N
    s_end = tl.minimum(t0 + BLOCK_M, T)

    acc_dq = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    acc_drec = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_dself = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_db1 = 0.0
    acc_db2 = 0.0

    for s0 in range(s_start, s_end, BLOCK_N):
        offs_n = s0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T

        k_tile = tl.load(K_ptr + pid_bh * stride_k_bh + offs_n[:, None] * stride_k_t + offs_d[None, :] * stride_k_d, mask=mask_n[:, None], other=0.0).to(tl.float32)
        src_k = tl.load(src_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=BOS_ID)
        p1_k = tl.load(p1_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=MISSING_ID)
        p2_k = tl.load(p2_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=MISSING_ID)
        doc_k = tl.load(doc_id_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=-2)

        k_valid = mask_n & (src_k != BOS_ID) & (src_k != MISSING_ID) & (p1_k != MISSING_ID)
        legal = (
            (offs_n[None, :] <= offs_m[:, None])
            & (doc_q[:, None] == doc_k[None, :])
            & q_valid[:, None]
            & k_valid[None, :]
        )
        p1_valid = (p1_k != BOS_ID) & (p1_k != MISSING_ID)
        same = (x_q[:, None] == p1_k[None, :]) & p1_valid[None, :]
        two = same & (prev_q[:, None] == p2_k[None, :]) & (p2_k[None, :] != MISSING_ID)

        s0_tile = tl.dot(q_tile, tl.trans(k_tile), input_precision="tf32") * gamma
        s0_tile += b1 * same.to(tl.float32) + b2 * two.to(tl.float32)
        if HAS_DUAL:
            dist = tl.maximum(offs_m[:, None] - offs_n[None, :], 0).to(tl.float32)
            log_dist = _tl_log1p(dist)
            is_self = (offs_m[:, None] == offs_n[None, :]).to(tl.float32)
            s0_tile += rec_q[:, None] * log_dist + self_q[:, None] * is_self

        raw = tl.where(legal, tl.exp(tl.where(legal, s0_tile - l0_safe[:, None], -1e9)), 0.0)
        w_b = -d0_q[:, None] * raw
        acc_dq = acc_dq + tl.dot(w_b, k_tile, input_precision="tf32")
        acc_db1 = acc_db1 + tl.sum(tl.where(same, w_b, 0.0))
        acc_db2 = acc_db2 + tl.sum(tl.where(two, w_b, 0.0))
        if HAS_DUAL:
            acc_drec = acc_drec + tl.sum(w_b * log_dist, axis=1)
            acc_dself = acc_dself + tl.sum(w_b * is_self, axis=1)

    dq_ptrs = dQ_ptr + pid_bh * stride_q_bh + offs_m[:, None] * stride_q_t + offs_d[None, :] * stride_q_d
    tl.atomic_add(dq_ptrs, acc_dq, mask=mask_m[:, None])
    tl.atomic_add(d_beta1_ptr + h, acc_db1)
    tl.atomic_add(d_beta2_ptr + h, acc_db2)
    if HAS_DUAL:
        r_off = pid_bh * stride_r_bh + offs_m * stride_r_t
        tl.atomic_add(d_rec_ptr + r_off, acc_drec, mask=mask_m)
        tl.atomic_add(d_self_ptr + r_off, acc_dself, mask=mask_m)


@_triton_jit
def _copydoc_bwd_dkdv_fused_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    g_ctx_ptr,
    D1_eff_ptr,
    g_peak_eff_ptr,
    g_mass_ptr,
    g_lift_eff_ptr,
    D0_ptr,
    scale_ptr,
    beta1_ptr,
    beta2_ptr,
    credit_ptr,
    rec_ptr,
    self_ptr,
    x_ptr,
    prev_ptr,
    src_ptr,
    p1_ptr,
    p2_ptr,
    doc_id_ptr,
    doc_end_ptr,
    y_ptr,
    L0_ptr,
    L1_ptr,
    n_legal_ptr,
    R_t_ptr,
    peak_ptr,
    argmax_ptr,
    max_cnt_ptr,
    dK_ptr,
    dV_ptr,
    stride_q_bh,
    stride_q_t,
    stride_q_d,
    stride_k_bh,
    stride_k_t,
    stride_k_d,
    stride_v_bh,
    stride_v_t,
    stride_v_d,
    stride_r_bh,
    stride_r_t,
    stride_id_b,
    stride_id_t,
    stride_l_bh,
    stride_l_t,
    H: tl.constexpr,
    T,
    BOS_ID: tl.constexpr,
    MISSING_ID: tl.constexpr,
    HAS_WITNESS: tl.constexpr,
    HAS_DUAL: tl.constexpr,
    HAS_Y: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    """Backward Pass 3 (Key-outer Fused): dV + dK (direct + Term B + Term A) in one sweep."""
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    s0 = pid_n * BLOCK_N
    offs_n = s0 + tl.arange(0, BLOCK_N)
    offs_n_prev = tl.maximum(offs_n - 1, 0)
    offs_d = tl.arange(0, BLOCK_D)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_n = offs_n < T
    id_base = b * stride_id_b

    k_tile = tl.load(K_ptr + pid_bh * stride_k_bh + offs_n[:, None] * stride_k_t + offs_d[None, :] * stride_k_d, mask=mask_n[:, None], other=0.0).to(tl.float32)
    v_tile = tl.load(V_ptr + pid_bh * stride_v_bh + offs_n[:, None] * stride_v_t + offs_dv[None, :] * stride_v_d, mask=mask_n[:, None], other=0.0).to(tl.float32)

    src_k = tl.load(src_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=BOS_ID)
    p1_k = tl.load(p1_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=MISSING_ID)
    p2_k = tl.load(p2_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=MISSING_ID)
    doc_k = tl.load(doc_id_ptr + id_base + offs_n * stride_id_t, mask=mask_n, other=-2)
    k_valid = mask_n & (src_k != BOS_ID) & (src_k != MISSING_ID) & (p1_k != MISSING_ID)
    p1_valid = (p1_k != BOS_ID) & (p1_k != MISSING_ID)

    gamma = tl.load(scale_ptr + h).to(tl.float32)
    b1 = tl.load(beta1_ptr + h).to(tl.float32)
    b2 = tl.load(beta2_ptr + h).to(tl.float32)

    if HAS_WITNESS:
        credit_h = tl.load(credit_ptr + h).to(tl.float32)
        kp_tile = tl.load(K_ptr + pid_bh * stride_k_bh + offs_n_prev[:, None] * stride_k_t + offs_d[None, :] * stride_k_d, mask=mask_n[:, None], other=0.0).to(tl.float32)
        src_kp = tl.load(src_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=BOS_ID)
        p1_kp = tl.load(p1_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=MISSING_ID)
        p2_kp = tl.load(p2_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=MISSING_ID)
        doc_kp = tl.load(doc_id_ptr + id_base + offs_n_prev * stride_id_t, mask=mask_n, other=-2)
        kp_valid = mask_n & (offs_n >= 1) & (src_kp != BOS_ID) & (src_kp != MISSING_ID) & (p1_kp != MISSING_ID)
        p1_kp_valid = (p1_kp != BOS_ID) & (p1_kp != MISSING_ID)
    else:
        credit_h = 0.0

    s_last = tl.minimum(s0 + BLOCK_N - 1, T - 1)
    t_max = tl.load(doc_end_ptr + id_base + s_last * stride_id_t)
    t_start = (s0 // BLOCK_M) * BLOCK_M
    t_end = tl.minimum(t_max + 1, T)

    acc_dk = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    acc_dk_prev = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    acc_dv = tl.zeros((BLOCK_N, BLOCK_DV), dtype=tl.float32)

    for t0 in range(t_start, t_end, BLOCK_M):
        offs_m = t0 + tl.arange(0, BLOCK_M)
        offs_m_prev = tl.maximum(offs_m - 1, 0)
        mask_m = offs_m < T
        l_off = pid_bh * stride_l_bh + offs_m * stride_l_t

        q_tile = tl.load(Q_ptr + pid_bh * stride_q_bh + offs_m[:, None] * stride_q_t + offs_d[None, :] * stride_q_d, mask=mask_m[:, None], other=0.0).to(tl.float32)
        g_ctx_tile = tl.load(g_ctx_ptr + pid_bh * stride_v_bh + offs_m[:, None] * stride_v_t + offs_dv[None, :] * stride_v_d, mask=mask_m[:, None], other=0.0).to(tl.float32)

        x_q = tl.load(x_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=BOS_ID)
        prev_q = tl.load(prev_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=MISSING_ID)
        doc_q = tl.load(doc_id_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=-1)
        q_valid = mask_m & (x_q != BOS_ID)
        y_q = tl.load(y_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=-100) if HAS_Y else tl.full((BLOCK_M,), -100, dtype=tl.int32)

        l1_q = tl.load(L1_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
        l1_safe = tl.where(l1_q > -float("inf"), l1_q, 0.0)
        d1_eff = tl.load(D1_eff_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
        g_peak_eff = tl.load(g_peak_eff_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
        g_mass_q = tl.load(g_mass_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
        peak_q = tl.load(peak_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
        argmax_q = tl.load(argmax_ptr + l_off, mask=mask_m, other=-1)
        max_cnt_q = tl.load(max_cnt_ptr + l_off, mask=mask_m, other=1)
        peak_grad_unit = g_peak_eff / tl.maximum(max_cnt_q.to(tl.float32), 1.0)

        if HAS_DUAL:
            rec_q = tl.load(rec_ptr + pid_bh * stride_r_bh + offs_m * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
            self_q = tl.load(self_ptr + pid_bh * stride_r_bh + offs_m * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
        else:
            rec_q = tl.zeros((BLOCK_M,), dtype=tl.float32)
            self_q = tl.zeros((BLOCK_M,), dtype=tl.float32)

        legal = (
            (offs_n[None, :] <= offs_m[:, None])
            & (doc_q[:, None] == doc_k[None, :])
            & q_valid[:, None]
            & k_valid[None, :]
        )
        same = (x_q[:, None] == p1_k[None, :]) & p1_valid[None, :]
        two = same & (prev_q[:, None] == p2_k[None, :]) & (p2_k[None, :] != MISSING_ID)

        s0_tile = tl.dot(q_tile, tl.trans(k_tile), input_precision="tf32") * gamma
        s0_tile += b1 * same.to(tl.float32) + b2 * two.to(tl.float32)
        if HAS_DUAL:
            dist = tl.maximum(offs_m[:, None] - offs_n[None, :], 0).to(tl.float32)
            log_dist = _tl_log1p(dist)
            is_self = (offs_m[:, None] == offs_n[None, :]).to(tl.float32)
            s0_tile += rec_q[:, None] * log_dist + self_q[:, None] * is_self

        if HAS_WITNESS:
            hit = legal & same & (p2_k[None, :] != MISSING_ID)
            q_prev_tile = tl.load(Q_ptr + pid_bh * stride_q_bh + offs_m_prev[:, None] * stride_q_t + offs_d[None, :] * stride_q_d, mask=mask_m[:, None], other=0.0).to(tl.float32)
            x_qp = tl.load(x_ptr + id_base + offs_m_prev * stride_id_t, mask=mask_m, other=BOS_ID)
            prev_qp = tl.load(prev_ptr + id_base + offs_m_prev * stride_id_t, mask=mask_m, other=MISSING_ID)
            doc_qp = tl.load(doc_id_ptr + id_base + offs_m_prev * stride_id_t, mask=mask_m, other=-1)
            qp_valid = mask_m & (offs_m >= 1) & (x_qp != BOS_ID)
            l0_prev = tl.load(L0_ptr + pid_bh * stride_l_bh + offs_m_prev * stride_l_t, mask=mask_m, other=0.0).to(tl.float32)
            l0_prev_safe = tl.where(l0_prev > -float("inf"), l0_prev, 0.0)
            n_q = tl.load(n_legal_ptr + id_base + offs_m * stride_id_t, mask=mask_m, other=0.0).to(tl.float32)
            r_t_q = tl.load(R_t_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
            g_lift_eff = tl.load(g_lift_eff_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
            lift_term_q = g_lift_eff / (1.0 + r_t_q)

            legal_prev = (
                (offs_n_prev[None, :] <= offs_m_prev[:, None])
                & (doc_qp[:, None] == doc_kp[None, :])
                & qp_valid[:, None]
                & kp_valid[None, :]
            )
            same_p = (x_qp[:, None] == p1_kp[None, :]) & p1_kp_valid[None, :]
            two_p = same_p & (prev_qp[:, None] == p2_kp[None, :]) & (p2_kp[None, :] != MISSING_ID)
            s0_prev = tl.dot(q_prev_tile, tl.trans(kp_tile), input_precision="tf32") * gamma
            s0_prev += b1 * same_p.to(tl.float32) + b2 * two_p.to(tl.float32)
            if HAS_DUAL:
                rec_qp = tl.load(rec_ptr + pid_bh * stride_r_bh + offs_m_prev * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
                self_qp = tl.load(self_ptr + pid_bh * stride_r_bh + offs_m_prev * stride_r_t, mask=mask_m, other=0.0).to(tl.float32)
                s0_prev += rec_qp[:, None] * log_dist + self_qp[:, None] * is_self

            diag = tl.where(
                legal_prev,
                tl.exp(tl.where(legal_prev, s0_prev - l0_prev_safe[:, None], -1e9)),
                0.0,
            )
            ratio = n_q[:, None] * diag
            raw_loc = _tl_log1p(ratio) - 0.6931471805599453
            a_loc = hit & (raw_loc <= 3.0)
            local_w = tl.where(hit, tl.minimum(raw_loc, 3.0), 0.0)
            s1_tile = s0_tile + credit_h * local_w
        else:
            s1_tile = s0_tile

        alpha = tl.where(legal, tl.exp(tl.where(legal, s1_tile - l1_safe[:, None], -1e9)), 0.0)
        acc_dv = acc_dv + tl.dot(tl.trans(alpha), g_ctx_tile, input_precision="tf32")

        da = tl.dot(g_ctx_tile, tl.trans(v_tile), input_precision="tf32")
        if HAS_Y:
            match_y = legal & (src_k[None, :] == y_q[:, None])
            da = da + tl.where(match_y, g_mass_q[:, None], 0.0)
        ds1 = alpha * (da - d1_eff[:, None])
        is_unique = max_cnt_q[:, None] == 1
        is_max = tl.where(is_unique, offs_n[None, :] == argmax_q[:, None], legal & (s1_tile == peak_q[:, None]))
        ds1 = ds1 + tl.where(legal & is_max, peak_grad_unit[:, None], 0.0)

        if HAS_WITNESS:
            l0_q = tl.load(L0_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
            l0_safe = tl.where(l0_q > -float("inf"), l0_q, 0.0)
            d0_q = tl.load(D0_ptr + l_off, mask=mask_m, other=0.0).to(tl.float32)
            raw = tl.where(legal, tl.exp(tl.where(legal, s0_tile - l0_safe[:, None], -1e9)), 0.0)
            ds_combined = ds1 - d0_q[:, None] * raw
            acc_dk = acc_dk + tl.dot(tl.trans(ds_combined), q_tile, input_precision="tf32")

            d_ratio = tl.where(a_loc, ds1 * credit_h / (1.0 + ratio), 0.0) + tl.where(hit, lift_term_q[:, None], 0.0)
            w_a = diag * (n_q[:, None] * d_ratio)
            acc_dk_prev = acc_dk_prev + tl.dot(tl.trans(w_a), q_prev_tile, input_precision="tf32")
        else:
            acc_dk = acc_dk + tl.dot(tl.trans(ds1), q_tile, input_precision="tf32")

    dv_ptrs = dV_ptr + pid_bh * stride_v_bh + offs_n[:, None] * stride_v_t + offs_dv[None, :] * stride_v_d
    tl.store(dv_ptrs, acc_dv, mask=mask_n[:, None])
    dk_ptrs = dK_ptr + pid_bh * stride_k_bh + offs_n[:, None] * stride_k_t + offs_d[None, :] * stride_k_d
    tl.atomic_add(dk_ptrs, acc_dk, mask=mask_n[:, None])
    if HAS_WITNESS:
        mask_np = mask_n & (offs_n >= 1)
        dk_prev_ptrs = dK_ptr + pid_bh * stride_k_bh + offs_n_prev[:, None] * stride_k_t + offs_d[None, :] * stride_k_d
        tl.atomic_add(dk_prev_ptrs, acc_dk_prev, mask=mask_np[:, None])


@_triton_jit
def _fused_ce_mix_bwd_inplace_kernel(
    logits_ptr,
    labels_ptr,
    pre_gate_ptr,
    enabled_ptr,
    mass_ptr,
    guard_weight_ptr,
    w_mix_ptr,
    w_base_ptr,
    w_z_ptr,
    out_mix_ptr,
    out_base_ptr,
    out_z_ptr,
    out_peak_ptr,
    out_lse_ptr,
    out_gate_ptr,
    out_lam_ptr,
    out_d_pre_gate_ptr,
    out_d_mass_ptr,
    out_d_guard_row_ptr,
    stride_row,
    V,
    z_loss,
    HAS_POINTER: tl.constexpr,
    HAS_GUARD: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    PER_TOKEN_WEIGHTS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Fused Linear CE + ConfidenceGuard + z_loss + CopyDoc mix_nll with in-place d_logits."""
    row = tl.program_id(0)
    row_ptr = logits_ptr + row * stride_row

    y_i = tl.load(labels_ptr + row)
    valid = (y_i >= 0) & (y_i < V)

    m_i = -float("inf")
    d_i = 0.0
    for v0 in range(0, V, BLOCK_V):
        offs_v = v0 + tl.arange(0, BLOCK_V)
        mask_v = offs_v < V
        x = tl.load(row_ptr + offs_v, mask=mask_v, other=-float("inf")).to(tl.float32)
        b_max = tl.max(x, axis=0)
        m_new = tl.maximum(m_i, b_max)
        has_prev = m_i > -float("inf")
        d_i = d_i * tl.where(has_prev, tl.exp(tl.where(has_prev, m_i - m_new, 0.0)), 0.0)
        d_i = d_i + tl.sum(tl.where(mask_v, tl.exp(tl.where(mask_v, x - m_new, -1e9)), 0.0), axis=0)
        m_i = m_new

    lse = m_i + tl.log(d_i)
    peak = m_i - lse
    y_safe = tl.where(valid, y_i, 0)
    logit_y = tl.load(row_ptr + y_safe, mask=valid, other=0.0).to(tl.float32)
    base = tl.where(valid, lse - logit_y, 0.0)
    z_pen = tl.where(valid, z_loss * lse * lse, 0.0)

    if PER_TOKEN_WEIGHTS:
        wm = tl.load(w_mix_ptr + row).to(tl.float32)
        wb = tl.load(w_base_ptr + row).to(tl.float32)
        wz = tl.load(w_z_ptr + row).to(tl.float32)
    else:
        wm = tl.load(w_mix_ptr).to(tl.float32)
        wb = tl.load(w_base_ptr).to(tl.float32)
        wz = tl.load(w_z_ptr).to(tl.float32)

    if HAS_POINTER:
        pre_g = tl.load(pre_gate_ptr + row).to(tl.float32)
        en = tl.load(enabled_ptr + row) != 0
        mass = tl.load(mass_ptr + row).to(tl.float32)
        val = tl.minimum(tl.maximum(peak, -12.0), 0.0)
        conf_feat = (val + 3.0) / 3.0
        if HAS_GUARD:
            gw = tl.load(guard_weight_ptr).to(tl.float32)
            g = pre_g + gw * conf_feat
        else:
            g = pre_g
        sig_g = tl.sigmoid(g)
        lam = tl.where(en, sig_g, 0.0)
        nz = en & (mass > 0.0)
        ls_neg = _tl_logsigmoid(-g)
        ls_pos = _tl_logsigmoid(g)
        a = -base + tl.where(en, ls_neg, 0.0)
        b = tl.where(nz, ls_pos + tl.log(tl.where(nz, mass, 1.0)), -float("inf"))
        lae = _tl_logaddexp(a, b)
        mix = tl.where(valid, -lae, 0.0)
        r_lm = tl.where(nz, tl.sigmoid(a - b), 1.0)
        post_copy = tl.where(nz, tl.sigmoid(b - a), 0.0)

        tl.store(out_gate_ptr + row, g)
        tl.store(out_lam_ptr + row, lam)
        if COMPUTE_GRAD:
            d_gate = tl.where(valid & en, wm * (sig_g - post_copy), 0.0)
            d_mass = tl.where(valid & nz, -wm * tl.exp(ls_pos - lae), 0.0)
            tl.store(out_d_pre_gate_ptr + row, d_gate)
            tl.store(out_d_mass_ptr + row, d_mass)
            if HAS_GUARD:
                tl.store(out_d_guard_row_ptr + row, d_gate * conf_feat)
            c_base = tl.where(valid, wm * r_lm + wb, 0.0)
            c_z = tl.where(valid, wz * (2.0 * z_loss * lse), 0.0)
    else:
        mix = base
        if COMPUTE_GRAD:
            c_base = tl.where(valid, wm + wb, 0.0)
            c_z = tl.where(valid, wz * (2.0 * z_loss * lse), 0.0)

    tl.store(out_mix_ptr + row, mix)
    tl.store(out_base_ptr + row, base)
    tl.store(out_z_ptr + row, z_pen)
    tl.store(out_peak_ptr + row, peak)
    tl.store(out_lse_ptr + row, lse)

    if COMPUTE_GRAD:
        for v0 in range(0, V, BLOCK_V):
            offs_v = v0 + tl.arange(0, BLOCK_V)
            mask_v = offs_v < V
            x = tl.load(row_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
            p = tl.exp(x - lse)
            dl = (c_base + c_z) * p - tl.where(valid & (offs_v == y_i), c_base, 0.0)
            tl.store(row_ptr + offs_v, dl.to(row_ptr.dtype.element_ty), mask=mask_v)


# =============================================================================
# 3. Exact Tiled PyTorch Engine (O(B * T) Memory, Zero [B, T, T] Materialization)
# =============================================================================

def _tiled_copydoc_forward_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: torch.Tensor,
    beta1: torch.Tensor,
    beta2: torch.Tensor,
    credit: Optional[torch.Tensor],
    rec: Optional[torch.Tensor],
    self_bias: Optional[torch.Tensor],
    x: torch.Tensor,
    prev: torch.Tensor,
    src: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    doc_id: torch.Tensor,
    doc_start: torch.Tensor,
    y: Optional[torch.Tensor],
    *,
    bos_id: int,
    missing_id: int,
    use_witness: bool,
    block_m: int = 64,
    block_n: int = 64,
) -> Dict[str, torch.Tensor]:
    """Exact tiled O(B * T)-memory forward for CopyDoc (1x64) and DualCopyDoc (2x32)."""
    bsz, n_heads, seqlen, _ = q.shape
    dv = v.size(-1)
    dev = q.device
    has_dual = rec is not None and self_bias is not None
    has_y = y is not None

    qf = q.float()
    kf = k.float()
    vf = v.float()
    sc_v = scale.float().view(1, n_heads, 1, 1)
    b1_v = beta1.float().view(1, n_heads, 1, 1)
    b2_v = beta2.float().view(1, n_heads, 1, 1)
    cr_v = credit.float().view(1, n_heads, 1, 1) if use_witness else None

    q_valid_all = x != bos_id
    k_valid_all = (src != bos_id) & (src != missing_id) & (p1 != missing_id)
    p1_valid_all = (p1 != bos_id) & (p1 != missing_id)
    p2_valid_all = p2 != missing_id

    L0 = torch.full((bsz, n_heads, seqlen), -float("inf"), dtype=torch.float32, device=dev)
    n_legal = torch.zeros((bsz, seqlen), dtype=torch.float32, device=dev)
    present = torch.zeros((bsz, seqlen), dtype=torch.bool, device=dev)

    # ---- Pass 1: Compute L_0 [B, H, T], n_legal [B, T], present [B, T] ----
    for t0 in range(0, seqlen, block_m):
        t1 = min(seqlen, t0 + block_m)
        bm = t1 - t0
        t_idx = torch.arange(t0, t1, device=dev)
        q_t = qf[:, :, t0:t1]
        x_q = x[:, t0:t1]
        prev_q = prev[:, t0:t1]
        doc_q = doc_id[:, t0:t1]
        qv = q_valid_all[:, t0:t1]
        rec_q = rec[:, :, t0:t1].float() if has_dual else None
        self_q = self_bias[:, :, t0:t1].float() if has_dual else None

        s_min = int(doc_start[:, t0].min().item()) if seqlen > 0 else 0
        s_start = (s_min // block_n) * block_n

        m_i = torch.full((bsz, n_heads, bm), -float("inf"), dtype=torch.float32, device=dev)
        l_i = torch.zeros((bsz, n_heads, bm), dtype=torch.float32, device=dev)
        cnt_i = torch.zeros((bsz, bm), dtype=torch.int32, device=dev)

        for s0 in range(s_start, t1, block_n):
            s1 = min(seqlen, s0 + block_n)
            s_idx = torch.arange(s0, s1, device=dev)
            k_s = kf[:, :, s0:s1]
            p1_k = p1[:, s0:s1]
            p2_k = p2[:, s0:s1]
            doc_k = doc_id[:, s0:s1]
            kv = k_valid_all[:, s0:s1]

            legal = (
                (s_idx[None, None, :] <= t_idx[None, :, None])
                & (doc_q[:, :, None] == doc_k[:, None, :])
                & qv[:, :, None]
                & kv[:, None, :]
            )
            if not bool(legal.any()):
                continue

            same = (x_q[:, :, None] == p1_k[:, None, :]) & p1_valid_all[:, None, s0:s1]
            two = same & (prev_q[:, :, None] == p2_k[:, None, :]) & p2_valid_all[:, None, s0:s1]

            s0_tile = torch.einsum("bhmd,bhnd->bhmn", q_t, k_s) * sc_v
            s0_tile = s0_tile + b1_v * same[:, None] + b2_v * two[:, None]
            if has_dual:
                dist = (t_idx[:, None] - s_idx[None, :]).clamp_min(0)
                log_dist = torch.log1p(dist.float())[None, None]
                is_self = (dist == 0).float()[None, None]
                s0_tile = s0_tile + rec_q[..., None] * log_dist + self_q[..., None] * is_self

            legal_h = legal[:, None]
            s0_masked = s0_tile.masked_fill(~legal_h, -float("inf"))
            m_tile = s0_masked.amax(dim=-1)
            m_new = torch.maximum(m_i, m_tile)
            has_prev = m_i > -float("inf")
            a_scale = torch.where(has_prev, torch.exp(torch.where(has_prev, m_i - m_new, 0.0)), 0.0)
            p_tile = torch.where(legal_h, torch.exp(torch.where(legal_h, s0_tile - m_new[..., None], -1e9)), 0.0)
            l_i = l_i * a_scale + p_tile.sum(dim=-1)
            cnt_i = cnt_i + legal.to(torch.int32).sum(dim=-1)
            m_i = m_new

        pres_t = cnt_i > 0
        present[:, t0:t1] = pres_t
        n_legal[:, t0:t1] = (cnt_i.float() - 1.0).clamp_min(0.0)
        pres_h = pres_t[:, None]
        L0[:, :, t0:t1] = torch.where(pres_h, m_i + torch.log(torch.where(pres_h, l_i, 1.0)), -float("inf"))

    # ---- Pass 2: Witness diagonal + online softmax + fused target_mass ----
    ctx_out = torch.zeros((bsz, n_heads, seqlen, dv), dtype=torch.float32, device=dev)
    L1 = torch.full((bsz, n_heads, seqlen), -float("inf"), dtype=torch.float32, device=dev)
    peak = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    sharp = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    lift = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    mass = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    R_t = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    raw_lift = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    argmax_idx = torch.full((bsz, n_heads, seqlen), -1, dtype=torch.int32, device=dev)
    max_cnt = torch.zeros((bsz, n_heads, seqlen), dtype=torch.int32, device=dev)

    L0_safe = torch.where(L0 > -float("inf"), L0, 0.0)

    for t0 in range(0, seqlen, block_m):
        t1 = min(seqlen, t0 + block_m)
        bm = t1 - t0
        t_idx = torch.arange(t0, t1, device=dev)
        t_prev_idx = (t_idx - 1).clamp_min(0)
        q_t = qf[:, :, t0:t1]
        x_q = x[:, t0:t1]
        prev_q = prev[:, t0:t1]
        doc_q = doc_id[:, t0:t1]
        qv = q_valid_all[:, t0:t1]
        y_q = y[:, t0:t1] if has_y else None
        rec_q = rec[:, :, t0:t1].float() if has_dual else None
        self_q = self_bias[:, :, t0:t1].float() if has_dual else None

        if use_witness:
            q_tp = qf[:, :, t_prev_idx]
            x_qp = x[:, t_prev_idx]
            prev_qp = prev[:, t_prev_idx]
            doc_qp = doc_id[:, t_prev_idx]
            qvp = q_valid_all[:, t_prev_idx] & (t_idx[None, :] >= 1)
            l0_prev_t = L0_safe[:, :, t_prev_idx]
            n_q = n_legal[:, t0:t1]
            rec_qp = rec[:, :, t_prev_idx].float() if has_dual else None
            self_qp = self_bias[:, :, t_prev_idx].float() if has_dual else None

        s_min = int(doc_start[:, t0].min().item()) if seqlen > 0 else 0
        s_start = (s_min // block_n) * block_n

        m_i = torch.full((bsz, n_heads, bm), -float("inf"), dtype=torch.float32, device=dev)
        l_i = torch.zeros((bsz, n_heads, bm), dtype=torch.float32, device=dev)
        acc_v = torch.zeros((bsz, n_heads, bm, dv), dtype=torch.float32, device=dev)
        acc_mass = torch.zeros((bsz, n_heads, bm), dtype=torch.float32, device=dev)
        r_sum = torch.zeros((bsz, n_heads, bm), dtype=torch.float32, device=dev)
        h_sum = torch.zeros((bsz, n_heads, bm), dtype=torch.float32, device=dev)
        cnt_max = torch.zeros((bsz, n_heads, bm), dtype=torch.int32, device=dev)
        arg_max = torch.full((bsz, n_heads, bm), -1, dtype=torch.int32, device=dev)

        for s0 in range(s_start, t1, block_n):
            s1 = min(seqlen, s0 + block_n)
            s_idx = torch.arange(s0, s1, device=dev)
            s_prev_idx = (s_idx - 1).clamp_min(0)
            k_s = kf[:, :, s0:s1]
            v_s = vf[:, :, s0:s1]
            src_k = src[:, s0:s1]
            p1_k = p1[:, s0:s1]
            p2_k = p2[:, s0:s1]
            doc_k = doc_id[:, s0:s1]
            kv = k_valid_all[:, s0:s1]

            legal = (
                (s_idx[None, None, :] <= t_idx[None, :, None])
                & (doc_q[:, :, None] == doc_k[:, None, :])
                & qv[:, :, None]
                & kv[:, None, :]
            )
            if not bool(legal.any()):
                continue

            same = (x_q[:, :, None] == p1_k[:, None, :]) & p1_valid_all[:, None, s0:s1]
            two = same & (prev_q[:, :, None] == p2_k[:, None, :]) & p2_valid_all[:, None, s0:s1]

            s1_tile = torch.einsum("bhmd,bhnd->bhmn", q_t, k_s) * sc_v
            s1_tile = s1_tile + b1_v * same[:, None] + b2_v * two[:, None]
            if has_dual:
                dist = (t_idx[:, None] - s_idx[None, :]).clamp_min(0)
                log_dist = torch.log1p(dist.float())[None, None]
                is_self = (dist == 0).float()[None, None]
                s1_tile = s1_tile + rec_q[..., None] * log_dist + self_q[..., None] * is_self

            if use_witness:
                hit = (legal & same & p2_valid_all[:, None, s0:s1])[:, None]
                k_sp = kf[:, :, s_prev_idx]
                p1_kp = p1[:, s_prev_idx]
                p2_kp = p2[:, s_prev_idx]
                doc_kp = doc_id[:, s_prev_idx]
                kvp = k_valid_all[:, s_prev_idx] & (s_idx[None, :] >= 1)

                legal_prev = (
                    (s_prev_idx[None, None, :] <= t_prev_idx[None, :, None])
                    & (doc_qp[:, :, None] == doc_kp[:, None, :])
                    & qvp[:, :, None]
                    & kvp[:, None, :]
                )[:, None]
                same_p = ((x_qp[:, :, None] == p1_kp[:, None, :]) & p1_valid_all[:, None, s_prev_idx])[:, None]
                two_p = same_p & ((prev_qp[:, :, None] == p2_kp[:, None, :]) & p2_valid_all[:, None, s_prev_idx])[:, None]

                s0_prev = torch.einsum("bhmd,bhnd->bhmn", q_tp, k_sp) * sc_v
                s0_prev = s0_prev + b1_v * same_p + b2_v * two_p
                if has_dual:
                    s0_prev = s0_prev + rec_qp[..., None] * log_dist + self_qp[..., None] * is_self

                diag = torch.where(
                    legal_prev,
                    torch.exp(torch.where(legal_prev, s0_prev - l0_prev_t[..., None], -1e9)),
                    0.0,
                )
                ratio = n_q[:, None, :, None] * diag
                local_w = (torch.log1p(ratio) - _LN2).clamp(max=3.0) * hit
                s1_tile = s1_tile + cr_v * local_w
                r_sum = r_sum + (ratio * hit).sum(dim=-1)
                h_sum = h_sum + hit.float().sum(dim=-1)

            legal_h = legal[:, None]
            s1_masked = s1_tile.masked_fill(~legal_h, -float("inf"))
            m_tile = s1_masked.amax(dim=-1)
            tile_has = m_tile > -float("inf")
            m_new = torch.maximum(m_i, m_tile)

            improved = tile_has & (m_tile > m_i)
            tied = tile_has & (m_tile == m_i)
            eq_new = (legal_h & (s1_tile == m_new[..., None])).to(torch.int32).sum(dim=-1)
            first_col = torch.where(
                legal_h & (s1_tile == m_tile[..., None]),
                s_idx.to(torch.int32)[None, None, None, :],
                torch.tensor(2147483647, dtype=torch.int32, device=dev),
            ).amin(dim=-1)
            cnt_max = torch.where(improved, eq_new, torch.where(tied, cnt_max + eq_new, cnt_max))
            arg_max = torch.where(improved, first_col, arg_max)

            has_prev = m_i > -float("inf")
            a_scale = torch.where(has_prev, torch.exp(torch.where(has_prev, m_i - m_new, 0.0)), 0.0)
            p_tile = torch.where(legal_h, torch.exp(torch.where(legal_h, s1_tile - m_new[..., None], -1e9)), 0.0)
            l_i = l_i * a_scale + p_tile.sum(dim=-1)
            acc_v = acc_v * a_scale[..., None] + torch.einsum("bhmn,bhnd->bhmd", p_tile, v_s)
            if has_y:
                match_y = (legal & (src_k[:, None, :] == y_q[:, :, None]))[:, None]
                acc_mass = acc_mass * a_scale + (p_tile * match_y).sum(dim=-1)
            m_i = m_new

        pres_h = present[:, None, t0:t1]
        inv_l = torch.where(pres_h, 1.0 / torch.where(pres_h, l_i, 1.0), 0.0)
        ctx_out[:, :, t0:t1] = acc_v * inv_l[..., None]
        lse1_t = torch.where(pres_h, m_i + torch.log(torch.where(pres_h, l_i, 1.0)), -float("inf"))
        L1[:, :, t0:t1] = lse1_t
        peak_t = torch.where(pres_h, m_i, 0.0)
        peak[:, :, t0:t1] = peak_t
        sharp[:, :, t0:t1] = torch.where(
            pres_h,
            (peak_t - torch.where(pres_h, lse1_t, 0.0)).clamp_min(_LN_SHARP_MIN),
            0.0,
        )
        mass[:, :, t0:t1] = torch.where(pres_h, acc_mass * inv_l, 0.0)
        argmax_idx[:, :, t0:t1] = arg_max
        max_cnt[:, :, t0:t1] = cnt_max
        if use_witness:
            R_t[:, :, t0:t1] = r_sum
            rl = torch.log1p(r_sum) - torch.log1p(h_sum)
            raw_lift[:, :, t0:t1] = rl
            lift[:, :, t0:t1] = rl.clamp(-3.0, 3.0)

    return dict(
        ctx=ctx_out,
        peak=peak,
        sharp=sharp,
        lift=lift,
        mass=mass,
        present=present,
        L0=L0,
        L1=L1,
        n_legal=n_legal,
        R_t=R_t,
        raw_lift=raw_lift,
        argmax_idx=argmax_idx,
        max_cnt=max_cnt,
    )


def _tiled_copydoc_backward_torch(
    g_ctx: torch.Tensor,
    g_peak: torch.Tensor,
    g_sharp: torch.Tensor,
    g_lift: torch.Tensor,
    g_mass: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: torch.Tensor,
    beta1: torch.Tensor,
    beta2: torch.Tensor,
    credit: Optional[torch.Tensor],
    rec: Optional[torch.Tensor],
    self_bias: Optional[torch.Tensor],
    x: torch.Tensor,
    prev: torch.Tensor,
    src: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    doc_id: torch.Tensor,
    doc_start: torch.Tensor,
    y: Optional[torch.Tensor],
    L0: torch.Tensor,
    L1: torch.Tensor,
    n_legal: torch.Tensor,
    R_t: torch.Tensor,
    raw_lift: torch.Tensor,
    ctx_out: torch.Tensor,
    peak: torch.Tensor,
    mass: torch.Tensor,
    present: torch.Tensor,
    argmax_idx: torch.Tensor,
    max_cnt: torch.Tensor,
    *,
    bos_id: int,
    missing_id: int,
    use_witness: bool,
    block_m: int = 64,
    block_n: int = 64,
) -> Dict[str, Optional[torch.Tensor]]:
    """Exact tiled O(B * T)-memory backward for CopyDoc + Witness + target_mass."""
    bsz, n_heads, seqlen, d_k = q.shape
    dv = v.size(-1)
    dev = q.device
    has_dual = rec is not None and self_bias is not None
    has_y = y is not None

    qf = q.float()
    kf = k.float()
    vf = v.float()
    g_ctxf = g_ctx.float()
    sc_v = scale.float().view(1, n_heads, 1, 1)
    b1_v = beta1.float().view(1, n_heads, 1, 1)
    b2_v = beta2.float().view(1, n_heads, 1, 1)
    cr_v = credit.float().view(1, n_heads, 1, 1) if use_witness else None

    pres_h = present[:, None, :]
    l1_safe = torch.where(L1 > -float("inf"), L1, 0.0)
    l0_safe = torch.where(L0 > -float("inf"), L0, 0.0)

    # Exact sharp derivative folding into D1_eff and g_peak_eff
    active_sharp = pres_h & (torch.exp(peak - l1_safe) >= 1e-6)
    g_sharp_act = torch.where(active_sharp, g_sharp.float(), 0.0)
    D1_eff = (g_ctxf * ctx_out).sum(dim=-1) + g_mass.float() * mass + g_sharp_act
    g_peak_eff = torch.where(pres_h, g_peak.float() + g_sharp_act, 0.0)
    peak_grad_unit = g_peak_eff / max_cnt.clamp_min(1).float()
    g_lift_eff = torch.where(
        (raw_lift >= -3.0) & (raw_lift <= 3.0), g_lift.float(), 0.0
    ) if use_witness else torch.zeros_like(L1)
    lift_term = g_lift_eff / (1.0 + R_t)

    q_valid_all = x != bos_id
    k_valid_all = (src != bos_id) & (src != missing_id) & (p1 != missing_id)
    p1_valid_all = (p1 != bos_id) & (p1 != missing_id)
    p2_valid_all = p2 != missing_id

    dQ_unscaled = torch.zeros_like(qf)
    dK_unscaled = torch.zeros_like(kf)
    dV = torch.zeros_like(vf)
    d_beta1 = torch.zeros(n_heads, dtype=torch.float32, device=dev)
    d_beta2 = torch.zeros(n_heads, dtype=torch.float32, device=dev)
    d_credit = torch.zeros(n_heads, dtype=torch.float32, device=dev) if use_witness else None
    d_rec = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev) if has_dual else None
    d_self = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev) if has_dual else None
    D0 = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)

    # ---- Backward Pass 1: Direct dS_1 + Witness Term A + dV + D_0 reduction ----
    for t0 in range(0, seqlen, block_m):
        t1 = min(seqlen, t0 + block_m)
        t_idx = torch.arange(t0, t1, device=dev)
        t_prev_idx = (t_idx - 1).clamp_min(0)
        q_t = qf[:, :, t0:t1]
        g_ctx_t = g_ctxf[:, :, t0:t1]
        x_q = x[:, t0:t1]
        prev_q = prev[:, t0:t1]
        doc_q = doc_id[:, t0:t1]
        qv = q_valid_all[:, t0:t1]
        y_q = y[:, t0:t1] if has_y else None
        rec_q = rec[:, :, t0:t1].float() if has_dual else None
        self_q = self_bias[:, :, t0:t1].float() if has_dual else None

        l1_t = l1_safe[:, :, t0:t1]
        d1_t = D1_eff[:, :, t0:t1]
        gm_t = g_mass.float()[:, :, t0:t1]
        pk_t = peak[:, :, t0:t1]
        arg_t = argmax_idx[:, :, t0:t1]
        cnt_t = max_cnt[:, :, t0:t1]
        pgu_t = peak_grad_unit[:, :, t0:t1]

        if use_witness:
            q_tp = qf[:, :, t_prev_idx]
            x_qp = x[:, t_prev_idx]
            prev_qp = prev[:, t_prev_idx]
            doc_qp = doc_id[:, t_prev_idx]
            qvp = q_valid_all[:, t_prev_idx] & (t_idx[None, :] >= 1)
            l0_prev_t = l0_safe[:, :, t_prev_idx]
            n_q = n_legal[:, t0:t1]
            lt_t = lift_term[:, :, t0:t1]
            rec_qp = rec[:, :, t_prev_idx].float() if has_dual else None
            self_qp = self_bias[:, :, t_prev_idx].float() if has_dual else None

        s_min = int(doc_start[:, t0].min().item()) if seqlen > 0 else 0
        s_start = (s_min // block_n) * block_n

        for s0 in range(s_start, t1, block_n):
            s1 = min(seqlen, s0 + block_n)
            s_idx = torch.arange(s0, s1, device=dev)
            s_prev_idx = (s_idx - 1).clamp_min(0)
            k_s = kf[:, :, s0:s1]
            v_s = vf[:, :, s0:s1]
            src_k = src[:, s0:s1]
            p1_k = p1[:, s0:s1]
            p2_k = p2[:, s0:s1]
            doc_k = doc_id[:, s0:s1]
            kv = k_valid_all[:, s0:s1]

            legal = (
                (s_idx[None, None, :] <= t_idx[None, :, None])
                & (doc_q[:, :, None] == doc_k[:, None, :])
                & qv[:, :, None]
                & kv[:, None, :]
            )
            if not bool(legal.any()):
                continue

            same = (x_q[:, :, None] == p1_k[:, None, :]) & p1_valid_all[:, None, s0:s1]
            two = same & (prev_q[:, :, None] == p2_k[:, None, :]) & p2_valid_all[:, None, s0:s1]

            s1_tile = torch.einsum("bhmd,bhnd->bhmn", q_t, k_s) * sc_v
            s1_tile = s1_tile + b1_v * same[:, None] + b2_v * two[:, None]
            if has_dual:
                dist = (t_idx[:, None] - s_idx[None, :]).clamp_min(0)
                log_dist = torch.log1p(dist.float())[None, None]
                is_self = (dist == 0).float()[None, None]
                s1_tile = s1_tile + rec_q[..., None] * log_dist + self_q[..., None] * is_self

            if use_witness:
                hit = (legal & same & p2_valid_all[:, None, s0:s1])[:, None]
                k_sp = kf[:, :, s_prev_idx]
                p1_kp = p1[:, s_prev_idx]
                p2_kp = p2[:, s_prev_idx]
                doc_kp = doc_id[:, s_prev_idx]
                kvp = k_valid_all[:, s_prev_idx] & (s_idx[None, :] >= 1)

                legal_prev = (
                    (s_prev_idx[None, None, :] <= t_prev_idx[None, :, None])
                    & (doc_qp[:, :, None] == doc_kp[:, None, :])
                    & qvp[:, :, None]
                    & kvp[:, None, :]
                )[:, None]
                same_p = ((x_qp[:, :, None] == p1_kp[:, None, :]) & p1_valid_all[:, None, s_prev_idx])[:, None]
                two_p = same_p & ((prev_qp[:, :, None] == p2_kp[:, None, :]) & p2_valid_all[:, None, s_prev_idx])[:, None]

                s0_prev = torch.einsum("bhmd,bhnd->bhmn", q_tp, k_sp) * sc_v
                s0_prev = s0_prev + b1_v * same_p + b2_v * two_p
                if has_dual:
                    s0_prev = s0_prev + rec_qp[..., None] * log_dist + self_qp[..., None] * is_self

                diag = torch.where(
                    legal_prev,
                    torch.exp(torch.where(legal_prev, s0_prev - l0_prev_t[..., None], -1e9)),
                    0.0,
                )
                ratio = n_q[:, None, :, None] * diag
                raw_loc = torch.log1p(ratio) - _LN2
                a_loc = hit & (raw_loc <= 3.0)
                local_w = raw_loc.clamp(max=3.0) * hit
                s1_tile = s1_tile + cr_v * local_w

            legal_h = legal[:, None]
            alpha = torch.where(legal_h, torch.exp(torch.where(legal_h, s1_tile - l1_t[..., None], -1e9)), 0.0)
            dV[:, :, s0:s1] += torch.einsum("bhmn,bhmd->bhnd", alpha, g_ctx_t)

            da = torch.einsum("bhmd,bhnd->bhmn", g_ctx_t, v_s)
            if has_y:
                match_y = (legal & (src_k[:, None, :] == y_q[:, :, None]))[:, None]
                da = da + torch.where(match_y, gm_t[..., None], 0.0)
            ds1 = alpha * (da - d1_t[..., None])

            is_unique = cnt_t[..., None] == 1
            is_max = torch.where(
                is_unique,
                s_idx.to(torch.int32)[None, None, None, :] == arg_t[..., None],
                legal_h & (s1_tile == pk_t[..., None]),
            )
            ds1 = ds1 + torch.where(legal_h & is_max, pgu_t[..., None], 0.0)

            dQ_unscaled[:, :, t0:t1] += torch.einsum("bhmn,bhnd->bhmd", ds1, k_s)
            dK_unscaled[:, :, s0:s1] += torch.einsum("bhmn,bhmd->bhnd", ds1, q_t)
            d_beta1 += (ds1 * same[:, None]).sum(dim=(0, 2, 3))
            d_beta2 += (ds1 * two[:, None]).sum(dim=(0, 2, 3))
            if has_dual:
                d_rec[:, :, t0:t1] += (ds1 * log_dist).sum(dim=-1)
                d_self[:, :, t0:t1] += (ds1 * is_self).sum(dim=-1)

            if use_witness:
                d_credit += (ds1 * local_w).sum(dim=(0, 2, 3))
                d_ratio = torch.where(a_loc, ds1 * cr_v / (1.0 + ratio), 0.0) + torch.where(hit, lt_t[..., None], 0.0)
                w_a = diag * (n_q[:, None, :, None] * d_ratio)
                # Shift indices to (t - 1, s - 1); rows t == 0 and cols s == 0 have w_a == 0.
                m_valid = t_idx >= 1
                n_valid = s_idx >= 1
                if bool(m_valid.any()) and bool(n_valid.any()):
                    t_dst = t_idx[m_valid] - 1
                    s_dst = s_idx[n_valid] - 1
                    wa_sub = w_a[:, :, m_valid][:, :, :, n_valid]
                    D0[:, :, t_dst] += wa_sub.sum(dim=-1)
                    dQ_unscaled[:, :, t_dst] += torch.einsum("bhmn,bhnd->bhmd", wa_sub, kf[:, :, s_dst])
                    dK_unscaled[:, :, s_dst] += torch.einsum("bhmn,bhmd->bhnd", wa_sub, qf[:, :, t_dst])
                    d_beta1 += (wa_sub * same_p[:, :, m_valid][:, :, :, n_valid]).sum(dim=(0, 2, 3))
                    d_beta2 += (wa_sub * two_p[:, :, m_valid][:, :, :, n_valid]).sum(dim=(0, 2, 3))
                    if has_dual:
                        ld_sub = log_dist[:, :, m_valid][:, :, :, n_valid]
                        is_sub = is_self[:, :, m_valid][:, :, :, n_valid]
                        d_rec[:, :, t_dst] += (wa_sub * ld_sub).sum(dim=-1)
                        d_self[:, :, t_dst] += (wa_sub * is_sub).sum(dim=-1)

    # ---- Backward Pass 2 (Lightweight S_0-only): Witness Term B (-D_0[t] * raw[t, s]) ----
    if use_witness and bool((D0 != 0).any()):
        for t0 in range(0, seqlen, block_m):
            t1 = min(seqlen, t0 + block_m)
            d0_t = D0[:, :, t0:t1]
            if not bool((d0_t != 0).any()):
                continue
            t_idx = torch.arange(t0, t1, device=dev)
            q_t = qf[:, :, t0:t1]
            x_q = x[:, t0:t1]
            prev_q = prev[:, t0:t1]
            doc_q = doc_id[:, t0:t1]
            qv = q_valid_all[:, t0:t1]
            l0_t = l0_safe[:, :, t0:t1]
            rec_q = rec[:, :, t0:t1].float() if has_dual else None
            self_q = self_bias[:, :, t0:t1].float() if has_dual else None

            s_min = int(doc_start[:, t0].min().item())
            s_start = (s_min // block_n) * block_n

            for s0 in range(s_start, t1, block_n):
                s1 = min(seqlen, s0 + block_n)
                s_idx = torch.arange(s0, s1, device=dev)
                k_s = kf[:, :, s0:s1]
                p1_k = p1[:, s0:s1]
                p2_k = p2[:, s0:s1]
                doc_k = doc_id[:, s0:s1]
                kv = k_valid_all[:, s0:s1]

                legal = (
                    (s_idx[None, None, :] <= t_idx[None, :, None])
                    & (doc_q[:, :, None] == doc_k[:, None, :])
                    & qv[:, :, None]
                    & kv[:, None, :]
                )
                if not bool(legal.any()):
                    continue

                same = (x_q[:, :, None] == p1_k[:, None, :]) & p1_valid_all[:, None, s0:s1]
                two = same & (prev_q[:, :, None] == p2_k[:, None, :]) & p2_valid_all[:, None, s0:s1]

                s0_tile = torch.einsum("bhmd,bhnd->bhmn", q_t, k_s) * sc_v
                s0_tile = s0_tile + b1_v * same[:, None] + b2_v * two[:, None]
                if has_dual:
                    dist = (t_idx[:, None] - s_idx[None, :]).clamp_min(0)
                    log_dist = torch.log1p(dist.float())[None, None]
                    is_self = (dist == 0).float()[None, None]
                    s0_tile = s0_tile + rec_q[..., None] * log_dist + self_q[..., None] * is_self

                legal_h = legal[:, None]
                raw = torch.where(legal_h, torch.exp(torch.where(legal_h, s0_tile - l0_t[..., None], -1e9)), 0.0)
                w_b = -d0_t[..., None] * raw

                dQ_unscaled[:, :, t0:t1] += torch.einsum("bhmn,bhnd->bhmd", w_b, k_s)
                dK_unscaled[:, :, s0:s1] += torch.einsum("bhmn,bhmd->bhnd", w_b, q_t)
                d_beta1 += (w_b * same[:, None]).sum(dim=(0, 2, 3))
                d_beta2 += (w_b * two[:, None]).sum(dim=(0, 2, 3))
                if has_dual:
                    d_rec[:, :, t0:t1] += (w_b * log_dist).sum(dim=-1)
                    d_self[:, :, t0:t1] += (w_b * is_self).sum(dim=-1)

    # Zero-atomic exact d_scale epilogue: d_gamma = <Q, dQ_unscaled>
    d_scale = (qf * dQ_unscaled).sum(dim=(0, 2, 3))
    dQ = (dQ_unscaled * sc_v).to(q.dtype)
    dK = (dK_unscaled * sc_v).to(k.dtype)
    dV = dV.to(v.dtype)

    return dict(
        dQ=dQ,
        dK=dK,
        dV=dV,
        d_scale=d_scale.to(scale.dtype),
        d_beta1=d_beta1.to(beta1.dtype),
        d_beta2=d_beta2.to(beta2.dtype),
        d_credit=d_credit.to(credit.dtype) if use_witness else None,
        d_rec=d_rec.to(rec.dtype) if has_dual else None,
        d_self=d_self.to(self_bias.dtype) if has_dual else None,
    )


# =============================================================================
# 4. Triton Launch Wrappers (Blackwell CUDA) & Unified Custom Autograd Function
# =============================================================================

def _can_use_triton_copydoc(q: torch.Tensor, v: torch.Tensor, use_triton: bool) -> bool:
    if not (use_triton and HAS_TRITON and q.is_cuda):
        return False
    d_k = q.size(-1)
    d_v = v.size(-1)
    return d_k in (32, 64) and d_v in (32, 64)


def _triton_copydoc_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: torch.Tensor,
    beta1: torch.Tensor,
    beta2: torch.Tensor,
    credit: Optional[torch.Tensor],
    rec: Optional[torch.Tensor],
    self_bias: Optional[torch.Tensor],
    x: torch.Tensor,
    prev: torch.Tensor,
    src: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    doc_id: torch.Tensor,
    doc_start: torch.Tensor,
    y: Optional[torch.Tensor],
    *,
    bos_id: int,
    missing_id: int,
    use_witness: bool,
    block_m: int = 64,
    block_n: int = 64,
) -> Dict[str, torch.Tensor]:
    bsz, n_heads, seqlen, d_k = q.shape
    dv = v.size(-1)
    dev = q.device
    has_dual = rec is not None and self_bias is not None
    has_y = y is not None

    q_c = q.float().contiguous()
    k_c = k.float().contiguous()
    v_c = v.float().contiguous()
    sc_c = scale.float().contiguous()
    b1_c = beta1.float().contiguous()
    b2_c = beta2.float().contiguous()
    cr_c = credit.float().contiguous() if use_witness else sc_c
    rec_c = rec.float().contiguous() if has_dual else q_c.new_empty(1)
    self_c = self_bias.float().contiguous() if has_dual else q_c.new_empty(1)

    x_i = x.to(torch.int32).contiguous()
    prev_i = prev.to(torch.int32).contiguous()
    src_i = src.to(torch.int32).contiguous()
    p1_i = p1.to(torch.int32).contiguous()
    p2_i = p2.to(torch.int32).contiguous()
    doc_i = doc_id.to(torch.int32).contiguous()
    dstart_i = doc_start.to(torch.int32).contiguous()
    y_i = y.to(torch.int32).contiguous() if has_y else x_i

    L0 = torch.empty((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    n_legal = torch.empty((bsz, seqlen), dtype=torch.float32, device=dev)
    present_i8 = torch.empty((bsz, seqlen), dtype=torch.int8, device=dev)

    grid = (triton.cdiv(seqlen, block_m), bsz * n_heads)
    _copydoc_fwd_pass1_kernel[grid](
        q_c, k_c, sc_c, b1_c, b2_c, rec_c, self_c,
        x_i, prev_i, src_i, p1_i, p2_i, doc_i, dstart_i,
        L0, n_legal, present_i8,
        q_c.stride(1), q_c.stride(2), q_c.stride(3),
        k_c.stride(1), k_c.stride(2), k_c.stride(3),
        rec_c.stride(1) if has_dual else 0, rec_c.stride(2) if has_dual else 0,
        x_i.stride(0), x_i.stride(1),
        L0.stride(1), L0.stride(2),
        H=n_heads, T=seqlen, BOS_ID=bos_id, MISSING_ID=missing_id,
        HAS_DUAL=has_dual, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=d_k,
    )

    ctx_out = torch.empty((bsz, n_heads, seqlen, dv), dtype=torch.float32, device=dev)
    L1 = torch.empty((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    peak = torch.empty((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    sharp = torch.empty((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    lift = torch.empty((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    mass = torch.empty((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    R_t = torch.empty((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    raw_lift = torch.empty((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    argmax_idx = torch.empty((bsz, n_heads, seqlen), dtype=torch.int32, device=dev)
    max_cnt = torch.empty((bsz, n_heads, seqlen), dtype=torch.int32, device=dev)

    _copydoc_fwd_pass2_kernel[grid](
        q_c, k_c, v_c, sc_c, b1_c, b2_c, cr_c, rec_c, self_c,
        x_i, prev_i, src_i, p1_i, p2_i, doc_i, dstart_i, y_i,
        L0, n_legal,
        ctx_out, L1, peak, sharp, lift, mass, R_t, raw_lift, argmax_idx, max_cnt,
        q_c.stride(1), q_c.stride(2), q_c.stride(3),
        k_c.stride(1), k_c.stride(2), k_c.stride(3),
        v_c.stride(1), v_c.stride(2), v_c.stride(3),
        rec_c.stride(1) if has_dual else 0, rec_c.stride(2) if has_dual else 0,
        x_i.stride(0), x_i.stride(1),
        L1.stride(1), L1.stride(2),
        H=n_heads, T=seqlen, BOS_ID=bos_id, MISSING_ID=missing_id,
        HAS_WITNESS=use_witness, HAS_DUAL=has_dual, HAS_Y=has_y,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=d_k, BLOCK_DV=dv,
    )

    return dict(
        ctx=ctx_out,
        peak=peak,
        sharp=sharp,
        lift=lift,
        mass=mass,
        present=present_i8.bool(),
        L0=L0,
        L1=L1,
        n_legal=n_legal,
        R_t=R_t,
        raw_lift=raw_lift,
        argmax_idx=argmax_idx,
        max_cnt=max_cnt,
    )


def _triton_copydoc_backward(
    g_ctx: torch.Tensor,
    g_peak: torch.Tensor,
    g_sharp: torch.Tensor,
    g_lift: torch.Tensor,
    g_mass: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: torch.Tensor,
    beta1: torch.Tensor,
    beta2: torch.Tensor,
    credit: Optional[torch.Tensor],
    rec: Optional[torch.Tensor],
    self_bias: Optional[torch.Tensor],
    x: torch.Tensor,
    prev: torch.Tensor,
    src: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    doc_id: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    y: Optional[torch.Tensor],
    L0: torch.Tensor,
    L1: torch.Tensor,
    n_legal: torch.Tensor,
    R_t: torch.Tensor,
    raw_lift: torch.Tensor,
    ctx_out: torch.Tensor,
    peak: torch.Tensor,
    mass: torch.Tensor,
    present: torch.Tensor,
    argmax_idx: torch.Tensor,
    max_cnt: torch.Tensor,
    *,
    bos_id: int,
    missing_id: int,
    use_witness: bool,
    block_m: int = 64,
    block_n: int = 64,
) -> Dict[str, Optional[torch.Tensor]]:
    bsz, n_heads, seqlen, d_k = q.shape
    dv = v.size(-1)
    dev = q.device
    has_dual = rec is not None and self_bias is not None
    has_y = y is not None

    q_c = q.float().contiguous()
    k_c = k.float().contiguous()
    v_c = v.float().contiguous()
    g_ctx_c = g_ctx.float().contiguous()
    sc_c = scale.float().contiguous()
    b1_c = beta1.float().contiguous()
    b2_c = beta2.float().contiguous()
    cr_c = credit.float().contiguous() if use_witness else sc_c
    rec_c = rec.float().contiguous() if has_dual else q_c.new_empty(1)
    self_c = self_bias.float().contiguous() if has_dual else q_c.new_empty(1)

    pres_h = present[:, None, :]
    l1_safe = torch.where(L1 > -float("inf"), L1, 0.0)
    active_sharp = pres_h & (torch.exp(peak - l1_safe) >= 1e-6)
    g_sharp_act = torch.where(active_sharp, g_sharp.float(), 0.0)
    D1_eff = ((g_ctx_c * ctx_out).sum(dim=-1) + g_mass.float() * mass + g_sharp_act).contiguous()
    g_peak_eff = torch.where(pres_h, g_peak.float() + g_sharp_act, 0.0).contiguous()
    g_mass_c = g_mass.float().contiguous()
    g_lift_eff = torch.where(
        (raw_lift >= -3.0) & (raw_lift <= 3.0), g_lift.float(), 0.0
    ).contiguous() if use_witness else torch.zeros_like(L1)

    x_i = x.to(torch.int32).contiguous()
    prev_i = prev.to(torch.int32).contiguous()
    src_i = src.to(torch.int32).contiguous()
    p1_i = p1.to(torch.int32).contiguous()
    p2_i = p2.to(torch.int32).contiguous()
    doc_i = doc_id.to(torch.int32).contiguous()
    dstart_i = doc_start.to(torch.int32).contiguous()
    dend_i = doc_end.to(torch.int32).contiguous()
    y_i = y.to(torch.int32).contiguous() if has_y else x_i

    dQ_unscaled = torch.zeros_like(q_c)
    dK_unscaled = torch.zeros_like(k_c)
    dV = torch.zeros_like(v_c)
    D0 = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev)
    d_credit = torch.zeros(n_heads, dtype=torch.float32, device=dev)
    d_beta1 = torch.zeros(n_heads, dtype=torch.float32, device=dev)
    d_beta2 = torch.zeros(n_heads, dtype=torch.float32, device=dev)
    d_rec = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev) if has_dual else q_c.new_empty(1)
    d_self = torch.zeros((bsz, n_heads, seqlen), dtype=torch.float32, device=dev) if has_dual else q_c.new_empty(1)

    grid_q = (triton.cdiv(seqlen, block_m), bsz * n_heads)
    _copydoc_bwd_dq_kernel[grid_q](
        q_c, k_c, v_c, g_ctx_c, D1_eff, g_peak_eff, g_mass_c, g_lift_eff,
        sc_c, b1_c, b2_c, cr_c, rec_c, self_c,
        x_i, prev_i, src_i, p1_i, p2_i, doc_i, dstart_i, y_i,
        L0, L1, n_legal, R_t, peak, argmax_idx, max_cnt,
        dQ_unscaled, D0, d_credit, d_beta1, d_beta2, d_rec, d_self,
        q_c.stride(1), q_c.stride(2), q_c.stride(3),
        k_c.stride(1), k_c.stride(2), k_c.stride(3),
        v_c.stride(1), v_c.stride(2), v_c.stride(3),
        rec_c.stride(1) if has_dual else 0, rec_c.stride(2) if has_dual else 0,
        x_i.stride(0), x_i.stride(1),
        L1.stride(1), L1.stride(2),
        H=n_heads, T=seqlen, BOS_ID=bos_id, MISSING_ID=missing_id,
        HAS_WITNESS=use_witness, HAS_DUAL=has_dual, HAS_Y=has_y,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=d_k, BLOCK_DV=dv,
    )

    if use_witness:
        _copydoc_bwd_termb_dq_kernel[grid_q](
            q_c, k_c, D0, L0, sc_c, b1_c, b2_c, rec_c, self_c,
            x_i, prev_i, src_i, p1_i, p2_i, doc_i, dstart_i,
            dQ_unscaled, d_beta1, d_beta2, d_rec, d_self,
            q_c.stride(1), q_c.stride(2), q_c.stride(3),
            k_c.stride(1), k_c.stride(2), k_c.stride(3),
            rec_c.stride(1) if has_dual else 0, rec_c.stride(2) if has_dual else 0,
            x_i.stride(0), x_i.stride(1),
            L0.stride(1), L0.stride(2),
            H=n_heads, T=seqlen, BOS_ID=bos_id, MISSING_ID=missing_id,
            HAS_DUAL=has_dual, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=d_k,
        )

    grid_k = (triton.cdiv(seqlen, block_n), bsz * n_heads)
    _copydoc_bwd_dkdv_fused_kernel[grid_k](
        q_c, k_c, v_c, g_ctx_c, D1_eff, g_peak_eff, g_mass_c, g_lift_eff, D0,
        sc_c, b1_c, b2_c, cr_c, rec_c, self_c,
        x_i, prev_i, src_i, p1_i, p2_i, doc_i, dend_i, y_i,
        L0, L1, n_legal, R_t, peak, argmax_idx, max_cnt,
        dK_unscaled, dV,
        q_c.stride(1), q_c.stride(2), q_c.stride(3),
        k_c.stride(1), k_c.stride(2), k_c.stride(3),
        v_c.stride(1), v_c.stride(2), v_c.stride(3),
        rec_c.stride(1) if has_dual else 0, rec_c.stride(2) if has_dual else 0,
        x_i.stride(0), x_i.stride(1),
        L1.stride(1), L1.stride(2),
        H=n_heads, T=seqlen, BOS_ID=bos_id, MISSING_ID=missing_id,
        HAS_WITNESS=use_witness, HAS_DUAL=has_dual, HAS_Y=has_y,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=d_k, BLOCK_DV=dv,
    )

    sc_v = sc_c.view(1, n_heads, 1, 1)
    d_scale = (q_c * dQ_unscaled).sum(dim=(0, 2, 3))
    return dict(
        dQ=(dQ_unscaled * sc_v).to(q.dtype),
        dK=(dK_unscaled * sc_v).to(k.dtype),
        dV=dV.to(v.dtype),
        d_scale=d_scale.to(scale.dtype),
        d_beta1=d_beta1.to(beta1.dtype),
        d_beta2=d_beta2.to(beta2.dtype),
        d_credit=d_credit.to(credit.dtype) if use_witness else None,
        d_rec=d_rec.to(rec.dtype) if has_dual else None,
        d_self=d_self.to(self_bias.dtype) if has_dual else None,
    )


class FusedCopyDocFunction(torch.autograd.Function):
    """O(B * T)-memory tiled autograd for CopyDoc / DualCopyDoc + Witness + target_mass."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: torch.Tensor,
        beta1: torch.Tensor,
        beta2: torch.Tensor,
        credit: Optional[torch.Tensor],
        rec: Optional[torch.Tensor],
        self_bias: Optional[torch.Tensor],
        x: torch.Tensor,
        prev: torch.Tensor,
        src: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        doc_id: torch.Tensor,
        y: Optional[torch.Tensor],
        bos_id: int,
        missing_id: int,
        use_witness: bool,
        block_m: int,
        block_n: int,
        use_triton: bool,
    ):
        doc_start, doc_end = compute_doc_bounds(doc_id)
        triton_ok = _can_use_triton_copydoc(q, v, use_triton)
        fn = _triton_copydoc_forward if triton_ok else _tiled_copydoc_forward_torch
        out = fn(
            q, k, v, scale, beta1, beta2, credit, rec, self_bias,
            x, prev, src, p1, p2, doc_id, doc_start, y,
            bos_id=bos_id, missing_id=missing_id, use_witness=use_witness,
            block_m=block_m, block_n=block_n,
        )

        # Save strictly O(B * H * T * D) and O(B * T) tensors - ZERO [B, T, T] tensors.
        empty = q.new_empty(0)
        ctx.save_for_backward(
            q, k, v, scale, beta1, beta2,
            credit if credit is not None else empty,
            rec if rec is not None else empty,
            self_bias if self_bias is not None else empty,
            x, prev, src, p1, p2, doc_id, doc_start, doc_end,
            y if y is not None else empty,
            out["L0"], out["L1"], out["n_legal"], out["R_t"], out["raw_lift"],
            out["ctx"], out["peak"], out["mass"], out["present"],
            out["argmax_idx"], out["max_cnt"],
        )
        ctx.has_credit = credit is not None
        ctx.has_dual = rec is not None and self_bias is not None
        ctx.has_y = y is not None
        ctx.bos_id = bos_id
        ctx.missing_id = missing_id
        ctx.use_witness = use_witness
        ctx.block_m = block_m
        ctx.block_n = block_n
        ctx.use_triton = triton_ok
        ctx.mark_non_differentiable(out["present"])
        return out["ctx"], out["peak"], out["sharp"], out["lift"], out["mass"], out["present"]

    @staticmethod
    def backward(ctx, g_ctx, g_peak, g_sharp, g_lift, g_mass, _g_present):
        (
            q, k, v, scale, beta1, beta2,
            credit_t, rec_t, self_t,
            x, prev, src, p1, p2, doc_id, doc_start, doc_end, y_t,
            L0, L1, n_legal, R_t, raw_lift,
            ctx_out, peak, mass, present, argmax_idx, max_cnt,
        ) = ctx.saved_tensors

        credit = credit_t if ctx.has_credit else None
        rec = rec_t if ctx.has_dual else None
        self_bias = self_t if ctx.has_dual else None
        y = y_t if ctx.has_y else None

        z_like = torch.zeros_like(L1)
        g_ctx = torch.zeros_like(ctx_out) if g_ctx is None else g_ctx
        g_peak = z_like if g_peak is None else g_peak
        g_sharp = z_like if g_sharp is None else g_sharp
        g_lift = z_like if g_lift is None else g_lift
        g_mass = z_like if g_mass is None else g_mass

        if ctx.use_triton:
            grads = _triton_copydoc_backward(
                g_ctx, g_peak, g_sharp, g_lift, g_mass,
                q, k, v, scale, beta1, beta2, credit, rec, self_bias,
                x, prev, src, p1, p2, doc_id, doc_start, doc_end, y,
                L0, L1, n_legal, R_t, raw_lift, ctx_out, peak, mass, present, argmax_idx, max_cnt,
                bos_id=ctx.bos_id, missing_id=ctx.missing_id, use_witness=ctx.use_witness,
                block_m=ctx.block_m, block_n=ctx.block_n,
            )
        else:
            grads = _tiled_copydoc_backward_torch(
                g_ctx, g_peak, g_sharp, g_lift, g_mass,
                q, k, v, scale, beta1, beta2, credit, rec, self_bias,
                x, prev, src, p1, p2, doc_id, doc_start, y,
                L0, L1, n_legal, R_t, raw_lift, ctx_out, peak, mass, present, argmax_idx, max_cnt,
                bos_id=ctx.bos_id, missing_id=ctx.missing_id, use_witness=ctx.use_witness,
                block_m=ctx.block_m, block_n=ctx.block_n,
            )

        return (
            grads["dQ"],
            grads["dK"],
            grads["dV"],
            grads["d_scale"],
            grads["d_beta1"],
            grads["d_beta2"],
            grads["d_credit"] if ctx.has_credit else None,
            grads["d_rec"] if ctx.has_dual else None,
            grads["d_self"] if ctx.has_dual else None,
            None, None, None, None, None, None, None,
            None, None, None, None, None, None,
        )


def flash_copydoc_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: torch.Tensor,
    beta1: torch.Tensor,
    beta2: torch.Tensor,
    x: torch.Tensor,
    prev: torch.Tensor,
    prev2: torch.Tensor,
    *,
    doc_id: Optional[torch.Tensor] = None,
    allowed: Any = None,
    y: Optional[torch.Tensor] = None,
    credit: Optional[torch.Tensor] = None,
    rec: Optional[torch.Tensor] = None,
    self_bias: Optional[torch.Tensor] = None,
    src: Optional[torch.Tensor] = None,
    p1: Optional[torch.Tensor] = None,
    p2: Optional[torch.Tensor] = None,
    bos_id: int = 0,
    missing_id: int = 32768,
    use_witness: bool = True,
    block_m: int = 64,
    block_n: int = 64,
    use_triton: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified O(B * T)-memory FlashCopyDoc + FlashWitness + target_mass entry point."""
    if doc_id is None:
        doc_id = extract_doc_id(x, allowed, bos_id=bos_id)
    src_t = x if src is None else src
    p1_t = prev if p1 is None else p1
    p2_t = prev2 if p2 is None else p2
    return FusedCopyDocFunction.apply(
        q, k, v, scale, beta1, beta2, credit, rec, self_bias,
        x, prev, src_t, p1_t, p2_t, doc_id, y,
        bos_id, missing_id, use_witness, block_m, block_n, use_triton,
    )


def apply_flash_copydoc(
    module: nn.Module,
    h: torch.Tensor,
    x: torch.Tensor,
    prev2: torch.Tensor,
    prev: torch.Tensor,
    allowed: Any = None,
    *,
    doc_id: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    draw: Optional[torch.Tensor] = None,
    bos_id: int = 0,
    missing_id: int = 32768,
    block_m: int = 64,
    block_n: int = 64,
    use_triton: bool = True,
) -> Dict[str, Any]:
    """Drop-in O(B * T) training forward sharing exact weights with v11_core.CopyDoc."""
    q = module.qn(module.q(h).float())
    key = module.kn(module.k(h).float())
    v = module.v(h).float()
    k = torch.cat((torch.zeros_like(key[:, :1]), key[:, :-1]), dim=1)

    use_witness = module.witness is not None
    scale = (module.scale() / 8.0).reshape(1)
    beta1 = module.beta1.float().reshape(1)
    beta2 = module.beta2.float().reshape(1)
    credit = module.witness.credit.float().reshape(1) if use_witness else None

    ctx, peak, _sharp, lift, mass, present = flash_copydoc_forward(
        q[:, None], k[:, None], v[:, None, :, : module.dv],
        scale, beta1, beta2, x, prev, prev2,
        doc_id=doc_id, allowed=allowed, y=y, credit=credit,
        bos_id=bos_id, missing_id=missing_id, use_witness=use_witness,
        block_m=block_m, block_n=block_n, use_triton=use_triton,
    )
    ctx_0 = ctx[:, 0]
    peak_0 = peak[:, 0]
    lift_0 = lift[:, 0]
    mass_0 = mass[:, 0]
    extra = module.witness.trust.float() * lift_0 if use_witness else 0.0
    gate = (
        module.gate(torch.cat((h, ctx_0.to(h.dtype), peak_0.to(h.dtype)[..., None]), dim=-1))
        .float()
        .squeeze(-1)
        + extra
    )
    if module.training and module.dropout:
        draw = torch.rand(gate.shape, device=x.device) if draw is None else draw
        drop_thr = getattr(module, "drop_buf", module.dropout)
        present = present & (draw >= drop_thr)
    lam = torch.where(present, gate.sigmoid(), 0.0)
    detail: Dict[str, Any] = {}
    if use_witness:
        detail["lift"] = lift_0.detach()
    if module.guard:
        detail.update(guard_weight=module.confidence, pre_gate=gate)
    return dict(
        target_mass_tensor=mass_0,
        target_mass=mass_0.detach(),
        src=x,
        lam=lam,
        gate_logit=gate,
        enabled=present,
        **detail,
    )


@lru_cache(maxsize=1)
def _compiled_dual_copydoc_ops():
    opts = {"triton.cudagraphs": False}

    def _prep(h, q_w, k_w, v_w, qn_w, kn_w, hc_w, hc_b, self_bias_1, log_scale, beta1, beta2, c0, c1):
        q = F.rms_norm(F.linear(h, q_w).float().unflatten(-1, (2, 32)), (32,), eps=1e-5) * qn_w.float()
        key = F.rms_norm(F.linear(h, k_w).float().unflatten(-1, (2, 32)), (32,), eps=1e-5) * kn_w.float()
        v = F.linear(h, v_w).unflatten(-1, (2, 32)).float()
        key_flat = key.flatten(-2)
        k_flat = torch.cat((torch.zeros_like(key_flat[:, :1]), key_flat[:, :-1]), dim=1)
        k_h = k_flat.unflatten(-1, (2, 32))
        ctrl = F.linear(h, hc_w, hc_b).float()
        mix_base, rec0_raw, rec1_raw, self0_raw = ctrl.unbind(-1)
        rec = torch.stack((2.0 * torch.tanh(rec0_raw), 2.0 * torch.tanh(rec1_raw)), dim=1)
        self_1 = 2.0 * torch.tanh(self_bias_1.float()).expand_as(self0_raw)
        self_bias = torch.stack((2.0 * torch.tanh(self0_raw), self_1), dim=1)
        scale = log_scale.clamp(math.log(0.125), math.log(4.0)).exp() / math.sqrt(32.0)
        credit = torch.stack((c0.float(), c1.float()))
        return (
            q.transpose(1, 2).contiguous(),
            k_h.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            scale,
            beta1.float(),
            beta2.float(),
            credit,
            rec,
            self_bias,
            mix_base,
        )

    def _post(h, ctx, peak, sharp, lift, mass, mix_base, t0, t1, u_cmp, w_sharp, gate_w, gate_b):
        extras_0 = t0.float() * lift[:, 0]
        extras_1 = t1.float() * lift[:, 1]
        mix_logit = (
            mix_base
            + u_cmp[0] * (peak[:, 0] - peak[:, 1])
            + u_cmp[1] * (sharp[:, 0] - sharp[:, 1])
            + u_cmp[2] * (lift[:, 0] - lift[:, 1])
        )
        pi0 = mix_logit.sigmoid()
        pi1 = 1.0 - pi0
        mass_mix = pi0 * mass[:, 0] + pi1 * mass[:, 1]
        ctx_cat = torch.cat((ctx[:, 0], ctx[:, 1]), dim=-1)
        peak_mix = pi0 * peak[:, 0] + pi1 * peak[:, 1]
        gate = (
            F.linear(torch.cat((h, ctx_cat.to(h.dtype), peak_mix.to(h.dtype)[..., None]), dim=-1), gate_w, gate_b)
            .float()
            .squeeze(-1)
            + pi0 * extras_0
            + pi1 * extras_1
            + w_sharp[0] * sharp[:, 0]
            + w_sharp[1] * sharp[:, 1]
        )
        lift_mix = pi0 * lift[:, 0] + pi1 * lift[:, 1]
        return mass_mix, gate, pi0, lift_mix

    return (
        torch.compile(_prep, dynamic=False, options=opts),
        torch.compile(_post, dynamic=False, options=opts),
    )


def apply_flash_dual_copydoc(
    module: nn.Module,
    h: torch.Tensor,
    x: torch.Tensor,
    prev2: torch.Tensor,
    prev: torch.Tensor,
    allowed: Any = None,
    *,
    doc_id: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    draw: Optional[torch.Tensor] = None,
    bos_id: int = 0,
    missing_id: int = 32768,
    block_m: int = 64,
    block_n: int = 64,
    use_triton: bool = True,
    compile_prep: bool = False,
) -> Dict[str, Any]:
    """Drop-in O(B * T) training forward sharing exact weights with v25_arms.DualCopyDoc."""
    fast_prep = (
        compile_prep and use_triton and HAS_TRITON and h.is_cuda
        and module.q.bias is None and module.k.bias is None and module.v.bias is None
    )
    if fast_prep:
        prep_fn, post_fn = _compiled_dual_copydoc_ops()
        q_t, k_t, v_t, scale, beta1, beta2, credit, rec, self_bias, mix_base = prep_fn(
            h, module.q.weight, module.k.weight, module.v.weight,
            module.qn_w, module.kn_w, module.head_ctrl.weight, module.head_ctrl.bias,
            module.self_bias_1, module.log_scale, module.beta1, module.beta2,
            module.witness[0].credit, module.witness[1].credit,
        )
    else:
        q = module._rms_head(module.q(h).float().unflatten(-1, (2, 32)), module.qn_w)
        key = module._rms_head(module.k(h).float().unflatten(-1, (2, 32)), module.kn_w)
        v = module.v(h).unflatten(-1, (2, 32)).float()
        key_flat = key.flatten(-2)
        k_flat = torch.cat((torch.zeros_like(key_flat[:, :1]), key_flat[:, :-1]), dim=1)
        k_h = k_flat.unflatten(-1, (2, 32))

        ctrl = module.head_ctrl(h).float()
        mix_base, rec0_raw, rec1_raw, self0_raw = ctrl.unbind(-1)
        rec = torch.stack((2.0 * torch.tanh(rec0_raw), 2.0 * torch.tanh(rec1_raw)), dim=1)
        self_1 = 2.0 * torch.tanh(module.self_bias_1.float()).expand_as(self0_raw)
        self_bias = torch.stack((2.0 * torch.tanh(self0_raw), self_1), dim=1)

        scale = module.log_scale.clamp(math.log(0.125), math.log(4.0)).exp() / math.sqrt(32.0)
        beta1 = module.beta1.float()
        beta2 = module.beta2.float()
        credit = torch.stack((module.witness[0].credit.float(), module.witness[1].credit.float()))
        q_t = q.transpose(1, 2).contiguous()
        k_t = k_h.transpose(1, 2).contiguous()
        v_t = v.transpose(1, 2).contiguous()

    ctx, peak, sharp, lift, mass, present = flash_copydoc_forward(
        q_t, k_t, v_t,
        scale, beta1, beta2, x, prev, prev2,
        doc_id=doc_id, allowed=allowed, y=y, credit=credit,
        rec=rec, self_bias=self_bias,
        bos_id=bos_id, missing_id=missing_id, use_witness=True,
        block_m=block_m, block_n=block_n, use_triton=use_triton,
    )

    if fast_prep:
        mass_mix, gate, pi0, lift_mix = post_fn(
            h, ctx, peak, sharp, lift, mass, mix_base,
            module.witness[0].trust, module.witness[1].trust,
            module.u_cmp, module.w_sharp, module.gate.weight, module.gate.bias,
        )
    else:
        extras_0 = module.witness[0].trust.float() * lift[:, 0]
        extras_1 = module.witness[1].trust.float() * lift[:, 1]
        mix_logit = (
            mix_base
            + module.u_cmp[0] * (peak[:, 0] - peak[:, 1])
            + module.u_cmp[1] * (sharp[:, 0] - sharp[:, 1])
            + module.u_cmp[2] * (lift[:, 0] - lift[:, 1])
        )
        pi0 = mix_logit.sigmoid()
        pi1 = 1.0 - pi0
        mass_mix = pi0 * mass[:, 0] + pi1 * mass[:, 1]
        ctx_cat = torch.cat((ctx[:, 0], ctx[:, 1]), dim=-1)
        peak_mix = pi0 * peak[:, 0] + pi1 * peak[:, 1]

        gate = (
            module.gate(torch.cat((h, ctx_cat.to(h.dtype), peak_mix.to(h.dtype)[..., None]), dim=-1))
            .float()
            .squeeze(-1)
            + pi0 * extras_0
            + pi1 * extras_1
            + module.w_sharp[0] * sharp[:, 0]
            + module.w_sharp[1] * sharp[:, 1]
        )
        lift_mix = pi0 * lift[:, 0] + pi1 * lift[:, 1]
    if module.training and module.dropout:
        draw = torch.rand(gate.shape, device=x.device) if draw is None else draw
        drop_thr = getattr(module, "drop_buf", module.dropout)
        present = present & (draw >= drop_thr)
    lam = torch.where(present, gate.sigmoid(), 0.0)
    return dict(
        target_mass_tensor=mass_mix,
        target_mass=mass_mix.detach(),
        src=x,
        lam=lam,
        gate_logit=gate,
        enabled=present,
        lift=lift_mix.detach(),
        pi0=pi0.detach(),
        guard_weight=module.confidence,
        pre_gate=gate,
    )


# =============================================================================
# 5. Fused Chunked Linear CE + ConfidenceGuard + z_loss + CopyDoc mix_nll
# =============================================================================

def _ce_mix_chunk_inplace_torch(
    logits_buf: torch.Tensor,
    y_c: torch.Tensor,
    pre_gate_c: Optional[torch.Tensor],
    enabled_c: Optional[torch.Tensor],
    mass_c: Optional[torch.Tensor],
    guard_weight: Optional[torch.Tensor],
    w_mix_c: torch.Tensor,
    w_base_c: torch.Tensor,
    w_z_c: torch.Tensor,
    *,
    z_loss: float,
    compute_grad: bool,
) -> Dict[str, Optional[torch.Tensor]]:
    """Exact FP32 chunk evaluation + analytic in-place d_logits writeback (CPU/fallback)."""
    vocab = logits_buf.size(-1)
    x = logits_buf.float()
    valid = (y_c >= 0) & (y_c < vocab)
    y_safe = torch.where(valid, y_c, 0)

    max_logit = x.amax(dim=-1)
    lse = max_logit + torch.log(torch.exp(x - max_logit[:, None]).sum(dim=-1))
    peak = max_logit - lse
    logit_y = x.gather(-1, y_safe[:, None]).squeeze(-1)
    base = torch.where(valid, lse - logit_y, 0.0)
    z_pen = torch.where(valid, z_loss * lse * lse, 0.0)

    has_ptr = pre_gate_c is not None and enabled_c is not None and mass_c is not None
    has_guard = has_ptr and guard_weight is not None

    d_pre_gate = None
    d_mass = None
    d_guard_sum = None
    gate_logit = None
    lam = None

    if has_ptr:
        val = peak.clamp(-12.0, 0.0)
        conf_feat = (val + 3.0) / 3.0
        g = pre_gate_c.float() + (guard_weight.float() * conf_feat if has_guard else 0.0)
        sig_g = torch.sigmoid(g)
        en = enabled_c.bool()
        lam = torch.where(en, sig_g, 0.0)
        mf = mass_c.float()
        nz = en & (mf > 0.0)
        ls_neg = F.logsigmoid(-g)
        ls_pos = F.logsigmoid(g)
        a = -base + torch.where(en, ls_neg, 0.0)
        b = torch.where(nz, ls_pos + torch.log(torch.where(nz, mf, 1.0)), -float("inf"))
        lae = torch.logaddexp(a, b)
        mix = torch.where(valid, -lae, 0.0)
        gate_logit = g
        if compute_grad:
            r_lm = torch.where(nz, torch.sigmoid(a - b), 1.0)
            post_copy = torch.where(nz, torch.sigmoid(b - a), 0.0)
            d_pre_gate = torch.where(valid & en, w_mix_c * (sig_g - post_copy), 0.0)
            # Analytically cancelled division-free d_mass (finite even at mass = 1e-38)
            d_mass = torch.where(valid & nz, -w_mix_c * torch.exp(ls_pos - lae), 0.0)
            if has_guard:
                d_guard_sum = (d_pre_gate * conf_feat).sum()
            c_base = torch.where(valid, w_mix_c * r_lm + w_base_c, 0.0)
            c_z = torch.where(valid, w_z_c * (2.0 * z_loss * lse), 0.0)
    else:
        mix = base
        if compute_grad:
            c_base = torch.where(valid, w_mix_c + w_base_c, 0.0)
            c_z = torch.where(valid, w_z_c * (2.0 * z_loss * lse), 0.0)

    if compute_grad:
        p = torch.exp(x - lse[:, None])
        d_logits = (c_base + c_z)[:, None] * p
        d_logits.scatter_add_(1, y_safe[:, None], -c_base[:, None])
        logits_buf.copy_(d_logits.to(logits_buf.dtype))

    return dict(
        mix=mix,
        base=base,
        z_pen=z_pen,
        peak=peak,
        lse=lse,
        gate_logit=gate_logit,
        lam=lam,
        d_pre_gate=d_pre_gate,
        d_mass=d_mass,
        d_guard_sum=d_guard_sum,
    )


def _ce_mix_chunk_inplace_triton(
    logits_buf: torch.Tensor,
    y_c: torch.Tensor,
    pre_gate_c: Optional[torch.Tensor],
    enabled_c: Optional[torch.Tensor],
    mass_c: Optional[torch.Tensor],
    guard_weight: Optional[torch.Tensor],
    w_mix_c: torch.Tensor,
    w_base_c: torch.Tensor,
    w_z_c: torch.Tensor,
    *,
    z_loss: float,
    compute_grad: bool,
    per_token_weights: bool,
    block_v: int = 2048,
) -> Dict[str, Optional[torch.Tensor]]:
    c_rows, vocab = logits_buf.shape
    dev = logits_buf.device
    has_ptr = pre_gate_c is not None and enabled_c is not None and mass_c is not None
    has_guard = has_ptr and guard_weight is not None

    y_i = y_c.to(torch.int32).contiguous()
    pg_f = pre_gate_c.float().contiguous() if has_ptr else logits_buf.new_empty(1, dtype=torch.float32)
    en_i = enabled_c.to(torch.int8).contiguous() if has_ptr else y_i
    ms_f = mass_c.float().contiguous() if has_ptr else pg_f
    gw_f = guard_weight.float().reshape(1).contiguous() if has_guard else pg_f

    out_mix = torch.empty(c_rows, dtype=torch.float32, device=dev)
    out_base = torch.empty(c_rows, dtype=torch.float32, device=dev)
    out_z = torch.empty(c_rows, dtype=torch.float32, device=dev)
    out_peak = torch.empty(c_rows, dtype=torch.float32, device=dev)
    out_lse = torch.empty(c_rows, dtype=torch.float32, device=dev)
    out_gate = torch.empty(c_rows, dtype=torch.float32, device=dev) if has_ptr else out_mix
    out_lam = torch.empty(c_rows, dtype=torch.float32, device=dev) if has_ptr else out_mix
    out_dpg = torch.empty(c_rows, dtype=torch.float32, device=dev) if (has_ptr and compute_grad) else out_mix
    out_dm = torch.empty(c_rows, dtype=torch.float32, device=dev) if (has_ptr and compute_grad) else out_mix
    out_dg_row = torch.empty(c_rows, dtype=torch.float32, device=dev) if (has_guard and compute_grad) else out_mix

    _fused_ce_mix_bwd_inplace_kernel[(c_rows,)](
        logits_buf, y_i, pg_f, en_i, ms_f, gw_f,
        w_mix_c.float().contiguous(), w_base_c.float().contiguous(), w_z_c.float().contiguous(),
        out_mix, out_base, out_z, out_peak, out_lse, out_gate, out_lam,
        out_dpg, out_dm, out_dg_row,
        logits_buf.stride(0), vocab, float(z_loss),
        HAS_POINTER=has_ptr, HAS_GUARD=has_guard,
        COMPUTE_GRAD=compute_grad, PER_TOKEN_WEIGHTS=per_token_weights,
        BLOCK_V=block_v,
    )

    return dict(
        mix=out_mix,
        base=out_base,
        z_pen=out_z,
        peak=out_peak,
        lse=out_lse,
        gate_logit=out_gate if has_ptr else None,
        lam=out_lam if has_ptr else None,
        d_pre_gate=out_dpg if (has_ptr and compute_grad) else None,
        d_mass=out_dm if (has_ptr and compute_grad) else None,
        d_guard_sum=out_dg_row.sum() if (has_guard and compute_grad) else None,
    )


class FusedLinearCopyCEFunction(torch.autograd.Function):
    """Zero-recomputation single-pass chunked Linear CE + ConfidenceGuard + z_loss + mix_nll.

    Computes exact loss and in-place chunked (dH, dW, d_pre_gate, d_mass, d_guard_weight)
    in 3 GEMMs total (zero checkpoint recomputation, zero [N, V] allocations).
    """

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        pre_gate: Optional[torch.Tensor],
        enabled: Optional[torch.Tensor],
        mass: Optional[torch.Tensor],
        guard_weight: Optional[torch.Tensor],
        z_loss: float,
        mix_weight: float,
        anchor_weight: float,
        z_weight: float,
        chunk: int,
        use_triton: bool,
        grad_enabled: bool = True,
    ):
        orig_shape = labels.shape
        h = hidden.reshape(-1, hidden.size(-1))
        y = labels.reshape(-1)
        n_tok, dim = h.shape
        vocab = weight.size(0)
        dev = h.device

        has_ptr = pre_gate is not None and enabled is not None and mass is not None
        has_guard = has_ptr and guard_weight is not None
        pg = pre_gate.reshape(-1) if has_ptr else None
        en = enabled.reshape(-1) if has_ptr else None
        ms = mass.reshape(-1) if has_ptr else None

        need_grad = bool(grad_enabled) and any(
            t is not None and t.requires_grad for t in (hidden, weight, pre_gate, mass, guard_weight)
        )
        need_dh = need_grad and hidden.requires_grad
        need_dw = need_grad and weight.requires_grad

        valid_denom = (y >= 0).sum().clamp_min(1).float()
        wm_val = (mix_weight if has_ptr else 0.0) / valid_denom
        wb_val = (anchor_weight if has_ptr else mix_weight) / valid_denom
        wz_val = z_weight / valid_denom

        mix_all = torch.empty(n_tok, dtype=torch.float32, device=dev)
        base_all = torch.empty(n_tok, dtype=torch.float32, device=dev)
        z_all = torch.empty(n_tok, dtype=torch.float32, device=dev)
        peak_all = torch.empty(n_tok, dtype=torch.float32, device=dev)
        gate_all = torch.empty(n_tok, dtype=torch.float32, device=dev) if has_ptr else torch.empty(0, device=dev)
        lam_all = torch.empty(n_tok, dtype=torch.float32, device=dev) if has_ptr else torch.empty(0, device=dev)

        dH = torch.empty_like(h) if need_dh else None
        dW = torch.zeros((vocab, dim), dtype=torch.float32, device=dev) if need_dw else None
        d_pre_gate = torch.empty(n_tok, dtype=torch.float32, device=dev) if (need_grad and has_ptr and pre_gate.requires_grad) else None
        d_mass = torch.empty(n_tok, dtype=torch.float32, device=dev) if (need_grad and has_ptr and mass.requires_grad) else None
        d_guard = torch.zeros((), dtype=torch.float32, device=dev) if (need_grad and has_guard and guard_weight.requires_grad) else None

        triton_ok = use_triton and HAS_TRITON and h.is_cuda
        dev_type = h.device.type
        compute_dtype = (
            torch.get_autocast_dtype(dev_type)
            if torch.is_autocast_enabled(dev_type)
            else h.dtype
        )
        h_comp = h.to(compute_dtype) if h.dtype != compute_dtype else h
        w_compute = weight.to(compute_dtype) if weight.dtype != compute_dtype else weight

        with torch.no_grad():
            for start in range(0, n_tok, chunk):
                end = min(n_tok, start + chunk)
                h_c = h_comp[start:end]
                logits_c = F.linear(h_c, w_compute).contiguous()
                pg_c = pg[start:end] if has_ptr else None
                en_c = en[start:end] if has_ptr else None
                ms_c = ms[start:end] if has_ptr else None

                if triton_ok:
                    res = _ce_mix_chunk_inplace_triton(
                        logits_c, y[start:end], pg_c, en_c, ms_c, guard_weight,
                        wm_val, wb_val, wz_val,
                        z_loss=z_loss, compute_grad=need_grad, per_token_weights=False,
                    )
                else:
                    res = _ce_mix_chunk_inplace_torch(
                        logits_c, y[start:end], pg_c, en_c, ms_c, guard_weight,
                        wm_val, wb_val, wz_val,
                        z_loss=z_loss, compute_grad=need_grad,
                    )

                mix_all[start:end] = res["mix"]
                base_all[start:end] = res["base"]
                z_all[start:end] = res["z_pen"]
                peak_all[start:end] = res["peak"]
                if has_ptr:
                    gate_all[start:end] = res["gate_logit"]
                    lam_all[start:end] = res["lam"]

                if need_grad:
                    if d_pre_gate is not None:
                        d_pre_gate[start:end] = res["d_pre_gate"]
                    if d_mass is not None:
                        d_mass[start:end] = res["d_mass"]
                    if d_guard is not None and res["d_guard_sum"] is not None:
                        d_guard = d_guard + res["d_guard_sum"]
                    if need_dh:
                        dH[start:end] = torch.matmul(logits_c.to(compute_dtype), w_compute).to(dH.dtype)
                    if need_dw:
                        if compute_dtype == torch.float32:
                            dW.addmm_(logits_c.transpose(0, 1), h_c)
                        else:
                            dW.add_(torch.matmul(logits_c.to(compute_dtype).transpose(0, 1), h_c).float())

        if has_ptr:
            loss = (mix_all * wm_val + base_all * wb_val + z_all * wz_val).sum()
        else:
            loss = (base_all * wb_val + z_all * wz_val).sum()

        empty = h.new_empty(0)
        ctx.save_for_backward(
            dH.view_as(hidden) if dH is not None else empty,
            dW.to(weight.dtype) if dW is not None else empty,
            d_pre_gate.view(orig_shape).to(pre_gate.dtype) if d_pre_gate is not None else empty,
            d_mass.view(orig_shape).to(mass.dtype) if d_mass is not None else empty,
            d_guard.to(guard_weight.dtype) if d_guard is not None else empty,
        )
        ctx.flags = (dH is not None, dW is not None, d_pre_gate is not None, d_mass is not None, d_guard is not None)

        mix_v = mix_all.view(orig_shape)
        base_v = base_all.view(orig_shape)
        z_v = z_all.view(orig_shape)
        peak_v = peak_all.view(orig_shape)
        gate_v = gate_all.view(orig_shape) if has_ptr else gate_all
        lam_v = lam_all.view(orig_shape) if has_ptr else lam_all
        ctx.mark_non_differentiable(mix_v, base_v, z_v, peak_v, gate_v, lam_v)
        return loss, mix_v, base_v, z_v, peak_v, gate_v, lam_v

    @staticmethod
    def backward(ctx, grad_loss, *_unused):
        dH, dW, d_pg, d_ms, d_gw = ctx.saved_tensors
        has_dh, has_dw, has_dpg, has_dms, has_dgw = ctx.flags
        g = grad_loss.float()
        return (
            (dH * g.to(dH.dtype)) if has_dh else None,
            (dW * g.to(dW.dtype)) if has_dw else None,
            None,
            (d_pg * g.to(d_pg.dtype)) if has_dpg else None,
            None,
            (d_ms * g.to(d_ms.dtype)) if has_dms else None,
            (d_gw * g.to(d_gw.dtype)) if has_dgw else None,
            None, None, None, None, None, None, None,
        )


class FusedChunkedLikelihoodFunction(torch.autograd.Function):
    """General per-token (mix, base, z_pen) drop-in for v11_core.likelihood with zero [N, V] state."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        pre_gate: Optional[torch.Tensor],
        enabled: Optional[torch.Tensor],
        mass: Optional[torch.Tensor],
        guard_weight: Optional[torch.Tensor],
        z_loss: float,
        chunk: int,
        use_triton: bool,
    ):
        orig_shape = labels.shape
        h = hidden.reshape(-1, hidden.size(-1))
        y = labels.reshape(-1)
        n_tok = h.size(0)
        dev = h.device

        has_ptr = pre_gate is not None and enabled is not None and mass is not None
        has_guard = has_ptr and guard_weight is not None
        pg = pre_gate.reshape(-1) if has_ptr else None
        en = enabled.reshape(-1) if has_ptr else None
        ms = mass.reshape(-1) if has_ptr else None

        mix_all = torch.empty(n_tok, dtype=torch.float32, device=dev)
        base_all = torch.empty(n_tok, dtype=torch.float32, device=dev)
        z_all = torch.empty(n_tok, dtype=torch.float32, device=dev)
        peak_all = torch.empty(n_tok, dtype=torch.float32, device=dev)
        gate_all = torch.empty(n_tok, dtype=torch.float32, device=dev) if has_ptr else torch.empty(0, device=dev)
        lam_all = torch.empty(n_tok, dtype=torch.float32, device=dev) if has_ptr else torch.empty(0, device=dev)

        triton_ok = use_triton and HAS_TRITON and h.is_cuda
        w_compute = weight.to(h.dtype) if weight.dtype != h.dtype else weight
        zero_w = torch.zeros((), dtype=torch.float32, device=dev)

        with torch.no_grad():
            for start in range(0, n_tok, chunk):
                end = min(n_tok, start + chunk)
                logits_c = F.linear(h[start:end], w_compute).contiguous()
                pg_c = pg[start:end] if has_ptr else None
                en_c = en[start:end] if has_ptr else None
                ms_c = ms[start:end] if has_ptr else None
                if triton_ok:
                    res = _ce_mix_chunk_inplace_triton(
                        logits_c, y[start:end], pg_c, en_c, ms_c, guard_weight,
                        zero_w, zero_w, zero_w,
                        z_loss=z_loss, compute_grad=False, per_token_weights=False,
                    )
                else:
                    res = _ce_mix_chunk_inplace_torch(
                        logits_c, y[start:end], pg_c, en_c, ms_c, guard_weight,
                        zero_w, zero_w, zero_w,
                        z_loss=z_loss, compute_grad=False,
                    )
                mix_all[start:end] = res["mix"]
                base_all[start:end] = res["base"]
                z_all[start:end] = res["z_pen"]
                peak_all[start:end] = res["peak"]
                if has_ptr:
                    gate_all[start:end] = res["gate_logit"]
                    lam_all[start:end] = res["lam"]

        empty = h.new_empty(0)
        ctx.save_for_backward(
            hidden, weight, labels,
            pre_gate if has_ptr else empty,
            enabled if has_ptr else empty,
            mass if has_ptr else empty,
            guard_weight if has_guard else empty,
        )
        ctx.has_ptr = has_ptr
        ctx.has_guard = has_guard
        ctx.z_loss = z_loss
        ctx.chunk = chunk
        ctx.triton_ok = triton_ok

        peak_v = peak_all.view(orig_shape)
        gate_v = gate_all.view(orig_shape) if has_ptr else gate_all
        lam_v = lam_all.view(orig_shape) if has_ptr else lam_all
        ctx.mark_non_differentiable(peak_v, gate_v, lam_v)
        return mix_all.view(orig_shape), base_all.view(orig_shape), z_all.view(orig_shape), peak_v, gate_v, lam_v

    @staticmethod
    def backward(ctx, g_mix, g_base, g_z, *_unused):
        hidden, weight, labels, pre_gate, enabled, mass, guard_weight = ctx.saved_tensors
        orig_shape = labels.shape
        h = hidden.reshape(-1, hidden.size(-1))
        y = labels.reshape(-1)
        n_tok, dim = h.shape
        vocab = weight.size(0)
        dev = h.device

        has_ptr = ctx.has_ptr
        has_guard = ctx.has_guard
        pg = pre_gate.reshape(-1) if has_ptr else None
        en = enabled.reshape(-1) if has_ptr else None
        ms = mass.reshape(-1) if has_ptr else None
        gw = guard_weight if has_guard else None

        wm = torch.zeros(n_tok, dtype=torch.float32, device=dev) if g_mix is None else g_mix.reshape(-1).float()
        wb = torch.zeros(n_tok, dtype=torch.float32, device=dev) if g_base is None else g_base.reshape(-1).float()
        wz = torch.zeros(n_tok, dtype=torch.float32, device=dev) if g_z is None else g_z.reshape(-1).float()

        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_dpg = has_ptr and ctx.needs_input_grad[3]
        need_dms = has_ptr and ctx.needs_input_grad[5]
        need_dgw = has_guard and ctx.needs_input_grad[6]

        dH = torch.empty_like(h) if need_dh else None
        dW = torch.zeros((vocab, dim), dtype=torch.float32, device=dev) if need_dw else None
        d_pg = torch.empty(n_tok, dtype=torch.float32, device=dev) if need_dpg else None
        d_ms = torch.empty(n_tok, dtype=torch.float32, device=dev) if need_dms else None
        d_gw = torch.zeros((), dtype=torch.float32, device=dev) if need_dgw else None

        w_compute = weight.to(h.dtype) if weight.dtype != h.dtype else weight
        for start in range(0, n_tok, ctx.chunk):
            end = min(n_tok, start + ctx.chunk)
            h_c = h[start:end]
            logits_c = F.linear(h_c, w_compute).contiguous()
            pg_c = pg[start:end] if has_ptr else None
            en_c = en[start:end] if has_ptr else None
            ms_c = ms[start:end] if has_ptr else None

            if ctx.triton_ok:
                res = _ce_mix_chunk_inplace_triton(
                    logits_c, y[start:end], pg_c, en_c, ms_c, gw,
                    wm[start:end], wb[start:end], wz[start:end],
                    z_loss=ctx.z_loss, compute_grad=True, per_token_weights=True,
                )
            else:
                res = _ce_mix_chunk_inplace_torch(
                    logits_c, y[start:end], pg_c, en_c, ms_c, gw,
                    wm[start:end], wb[start:end], wz[start:end],
                    z_loss=ctx.z_loss, compute_grad=True,
                )
            if d_pg is not None:
                d_pg[start:end] = res["d_pre_gate"]
            if d_ms is not None:
                d_ms[start:end] = res["d_mass"]
            if d_gw is not None and res["d_guard_sum"] is not None:
                d_gw = d_gw + res["d_guard_sum"]
            if need_dh:
                dH[start:end] = torch.matmul(logits_c, w_compute)
            if need_dw:
                if h_c.dtype == torch.float32:
                    dW.addmm_(logits_c.transpose(0, 1), h_c)
                else:
                    dW.add_(torch.matmul(logits_c.transpose(0, 1), h_c).float())

        return (
            dH.view_as(hidden) if dH is not None else None,
            dW.to(weight.dtype) if dW is not None else None,
            None,
            d_pg.view(orig_shape).to(pre_gate.dtype) if d_pg is not None else None,
            None,
            d_ms.view(orig_shape).to(mass.dtype) if d_ms is not None else None,
            d_gw.to(guard_weight.dtype) if d_gw is not None else None,
            None, None, None,
        )


def _unpack_pointer_for_ce(
    pointer: Optional[Dict[str, Any]],
    labels: torch.Tensor,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    if pointer is None:
        return None, None, None, None
    has_guard = "guard_weight" in pointer
    pre_gate = pointer["pre_gate"] if has_guard else pointer["gate_logit"]
    enabled = pointer["enabled"]
    guard_weight = pointer["guard_weight"] if has_guard else None
    if "target_mass_tensor" in pointer:
        mass = pointer["target_mass_tensor"]
    else:
        mass = (pointer["alpha"] * (pointer["src"][:, None, :] == labels[:, :, None])).sum(-1)
    return pre_gate, enabled, mass, guard_weight


_LARGE_VRAM_CACHE: Dict[int, bool] = {}


def _is_large_vram_cuda(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _LARGE_VRAM_CACHE.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_properties(device).total_memory >= 70 * (1 << 30)
        _LARGE_VRAM_CACHE[idx] = cached
    return cached


class FusedLinearCopyCE(nn.Module):
    """High-level zero-recompute chunked Linear CE + ConfidenceGuard + z_loss + CopyDoc mix_nll."""

    def __init__(self, chunk: int = 1024, *, use_triton: bool = True, auto_chunk: bool = False):
        super().__init__()
        self.chunk = int(chunk)
        self.use_triton = bool(use_triton)
        self.auto_chunk = bool(auto_chunk)

    def _effective_chunk(self, hidden: torch.Tensor, labels: torch.Tensor) -> int:
        if (self.auto_chunk and hidden.is_cuda and labels.numel() >= 32768
                and _is_large_vram_cuda(hidden.device)):
            return max(self.chunk, 8192)
        return self.chunk

    def forward(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        pointer: Optional[Dict[str, Any]] = None,
        *,
        z_loss: float = 0.0,
        anchor_weight: float = 0.08,
        mix_weight: float = 1.0,
        z_weight: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        pre_gate, enabled, mass, guard_weight = _unpack_pointer_for_ce(pointer, labels)
        chunk = self._effective_chunk(hidden, labels)
        loss, mix, base, z_pen, peak, gate_logit, lam = FusedLinearCopyCEFunction.apply(
            hidden, weight, labels, pre_gate, enabled, mass, guard_weight,
            float(z_loss), float(mix_weight), anchor_weight, float(z_weight),
            chunk, self.use_triton, torch.is_grad_enabled(),
        )
        if pointer is not None:
            pointer["target_mass"] = mass.detach()
            if "guard_weight" in pointer:
                pointer["log_p_max"] = peak.detach().clamp(-12.0, 0.0)
            pointer["gate_logit"] = gate_logit
            pointer["lam"] = lam
        return dict(
            loss=loss,
            mix=mix,
            base=base,
            z_loss=z_pen,
            peak=peak,
            gate_logit=gate_logit if pointer is not None else None,
            lam=lam if pointer is not None else None,
        )

    def likelihood(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        pointer: Optional[Dict[str, Any]] = None,
        *,
        z_loss: Optional[float] = None,
    ):
        """Drop-in per-token autograd equivalent of v11_core.likelihood with zero [N, V] state."""
        pre_gate, enabled, mass, guard_weight = _unpack_pointer_for_ce(pointer, labels)
        chunk = self._effective_chunk(hidden, labels)
        mix, base, z_pen, peak, gate_logit, lam = FusedChunkedLikelihoodFunction.apply(
            hidden, weight, labels, pre_gate, enabled, mass, guard_weight,
            float(z_loss or 0.0), chunk, self.use_triton,
        )
        if pointer is not None:
            pointer["target_mass"] = mass.detach()
            if "guard_weight" in pointer:
                pointer["log_p_max"] = peak.detach().clamp(-12.0, 0.0)
            pointer["gate_logit"] = gate_logit
            pointer["lam"] = lam
        return (mix, base, z_pen) if z_loss is not None else (mix, base)
