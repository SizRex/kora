"""Kora v2.7+ pretraining model, KORA2 state contract and exact parameter census."""

from __future__ import annotations

import math
from dataclasses import asdict
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

import blackwell_flash_copydoc_ce as flash
import blackwell_triton_ops as ops
from config_510m import BOS, IGNORE, SPECIAL, Config510M
from sigreg_510m import E2_KNOTS, E2_LAM_MAX, MaskedSIGReg

EPS = 1e-5
HASHES = (
    ((7639, 1000003, 2000000011), (29717, 1000033, 2000000033),
     (53411, 1000037, 2000000063), (79193, 1000039, 2000000087)),
    ((9157, 1000003, 2000000089), (41611, 1000033, 2000000099),
     (67801, 1000037, 2000000137), (95203, 1000081, 2000000141)),
)


def norm(width):
    return nn.RMSNorm(width, eps=EPS)


def matrix(inputs, outputs, std=None):
    layer = nn.Linear(inputs, outputs, bias=False)
    if std is not None:
        nn.init.normal_(layer.weight, std=std)
    return layer


def document_layout(x, missing):
    """The first column is a hard reset, including windows starting mid-document."""
    pos = torch.arange(x.size(1), device=x.device)
    starts = x.eq(BOS)
    docs = starts.cumsum(1, dtype=torch.int32)
    rel = pos - torch.where(starts, pos, 0).cummax(1).values
    seq = F.pad(x, (2, 0), value=missing)
    prev = seq[:, 1:-1].masked_fill(rel < 1, missing)
    prev2 = seq[:, :-2].masked_fill(rel < 2, missing)
    return docs, rel, prev2, prev


@lru_cache(maxsize=1)
def _flex():
    # Keep both compiled operators free of nested automatic CUDA graph capture.
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    options = {"triton.cudagraphs": False}
    return tuple(torch.compile(fn, dynamic=False, fullgraph=True, options=options)
                 for fn in (create_block_mask, flex_attention))


@lru_cache(maxsize=1)
def _flex_dynamic():
    # Dynamic FlexAttention for variable-length multi-document CUDA eval passes.
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    options = {"triton.cudagraphs": False}
    return tuple(torch.compile(fn, dynamic=True, fullgraph=True, options=options)
                 for fn in (create_block_mask, flex_attention))


def attention_layout(docs, use_flex, *, training=True):
    b, t = docs.shape
    if use_flex:
        if not training:
            # Single-document CUDA eval uses native Flash/cuDNN causal SDPA with O(1) mask memory.
            if bool((docs[:, 0] == docs[:, -1]).all()):
                return "causal", None
            if ops.HAS_TRITON:
                make, run = _flex() if t in (1024, 2048, 4096) else _flex_dynamic()
                def same_document_eval(batch, head, q, k):
                    return ((q >= k) & (q < t) & (k < t) &
                            (docs[batch, q.clamp_max(t-1)] == docs[batch, k.clamp_max(t-1)]))
                block = make(same_document_eval, B=b, H=None, Q_LEN=t, KV_LEN=t, device=str(docs.device))
                return run, block
        else:
            make, run = _flex()

            def same_document(batch, head, q, k):
                return ((q >= k) & (q < t) & (k < t) &
                        (docs[batch, q.clamp_max(t-1)] == docs[batch, k.clamp_max(t-1)]))

            block = make(same_document, B=b, H=None, Q_LEN=t, KV_LEN=t, device=str(docs.device))
            return run, block
    positions = torch.arange(t, device=docs.device)
    causal = positions[:, None] >= positions[None, :]
    return None, (causal & (docs[:, :, None] == docs[:, None, :]))[:, None]


def rotate(x, rope):
    # Split-half 50% pRoPE. Production pairs (j, j+32) for j in [0, 16).
    co, si = rope
    a, b = x.chunk(2, -1)
    n = a.size(-1)//2
    u, v = a[..., :n], b[..., :n]
    return torch.cat((u*co - v*si, a[..., n:], v*co + u*si, b[..., n:]), -1).to(x.dtype)


class _ShadowCast(torch.autograd.Function):
    """Use fixed-address BF16 shadow in forward/dx while routing dW back to FP32 master."""

    @staticmethod
    def forward(ctx, master, shadow, transpose_12):
        ctx.master_dtype = master.dtype
        ctx.transpose_12 = transpose_12
        return shadow.view_as(shadow)

    @staticmethod
    def backward(ctx, grad):
        if ctx.transpose_12:
            grad = grad.transpose(1, 2)
        return grad.to(ctx.master_dtype), None, None


def _use_bf16_shadow(x, shadow):
    if shadow is None or shadow.device != x.device:
        return False
    dev = x.device.type
    return (torch.is_autocast_enabled(dev) and torch.get_autocast_dtype(dev) == torch.bfloat16) or x.dtype == torch.bfloat16


def _shadow_weight(master, shadow, transpose_12=False):
    if master.requires_grad and torch.is_grad_enabled():
        return _ShadowCast.apply(master, shadow, transpose_12)
    return shadow


def _shadow_linear(x, weight, shadow):
    if shadow is not None and _use_bf16_shadow(x, shadow):
        x_bf = x if x.dtype == shadow.dtype else x.to(shadow.dtype)
        return F.linear(x_bf, _shadow_weight(weight, shadow, False))
    return F.linear(x, weight)


def _block_linear(x, weight, shadow, use_shadow):
    if use_shadow:
        x_bf = x if x.dtype == shadow.dtype else x.to(shadow.dtype)
        return F.linear(x_bf, _shadow_weight(weight, shadow, False))
    return F.linear(x, weight)


@lru_cache(maxsize=1)
def _raw_flex_attention():
    from torch.nn.attention.flex_attention import flex_attention
    return flex_attention


_COMPILED_BLOCK_CACHE = {}
_COMPILED_SEM_CACHE = {}
_COMPILED_ENGRAM_INJECT_CACHE = {}


def _get_compiled_engram_inject(use_shadow):
    fn = _COMPILED_ENGRAM_INJECT_CACHE.get(use_shadow)
    if fn is not None:
        return fn
    opts = {"triton.cudagraphs": False}

    def _inject(h, memory, gate_w, gate_b, out_w, out_s):
        gate = F.linear(torch.cat((h, memory), -1), gate_w, gate_b).float().sigmoid()
        return h + gate * _block_linear(memory, out_w, out_s, use_shadow)

    compiled = torch.compile(_inject, dynamic=False, options=opts)
    _COMPILED_ENGRAM_INJECT_CACHE[use_shadow] = compiled
    return compiled


def _semantic_body_4key(
    h, valid, pre_w, query_w, log_tau, read_w, out_w, out_s,
    gate_w, gate_b, b1, b2, offset, k1, k2, u, values_w,
    sem_heads, sem_side, sem_key, sem_lambda, collect_sig, has_out_shadow, bf16_shortlist,
):
    count = min(sem_side, 8)
    with torch.autocast(h.device.type, enabled=False):
        z = F.rms_norm(h.float(), (h.size(-1),), pre_w.float(), EPS)
        q = F.linear(z, query_w.float()).reshape(-1, sem_heads, 2, sem_key).transpose(0, 1)
        a, b = F.normalize(q, dim=-1, eps=1e-8).unbind(2)
        tau = log_tau.clamp(math.log(2.), math.log(32.)).exp()[:, None, None]
        k1_n = F.normalize(k1.float(), dim=-1)
        k2_n = F.normalize(k2.float(), dim=-1)
        u_n = F.normalize(u.float(), dim=-1)
        code = F.normalize(torch.cat((a[..., :8], b[..., :8]), -1), dim=-1)
        with torch.no_grad():
            if bf16_shortlist:
                left_s = torch.bmm(a.detach().to(torch.bfloat16), k1_n.detach().to(torch.bfloat16).mT).float() * tau.detach()
                right_s = torch.bmm(b.detach().to(torch.bfloat16), k2_n.detach().to(torch.bfloat16).mT).float() * tau.detach()
                term_s = torch.bmm(code.detach().to(torch.bfloat16), u_n.detach().to(torch.bfloat16).mT).float()
            else:
                left_s = torch.bmm(a.detach(), k1_n.detach().mT) * tau.detach()
                right_s = torch.bmm(b.detach(), k2_n.detach().mT) * tau.detach()
                term_s = torch.bmm(code.detach(), u_n.detach().mT)
            av, ai = (left_s + b1[:, None]).topk(count)
            bv, bi = (right_s + b2[:, None]).topk(count)
            score, pair = (av[..., :, None] + bv[..., None, :]).flatten(-2).topk(8)
            i = ai.gather(-1, pair // count)
            j = bi.gather(-1, pair % count)
            order = (score + sem_lambda * term_s.gather(-1, i ^ j)).topk(4).indices
            i, j = i.gather(-1, order), j.gather(-1, order)
        h_off = offset // sem_side
        k1_sel = F.embedding(i + h_off, k1_n.reshape(-1, sem_key))
        k2_sel = F.embedding(j + h_off, k2_n.reshape(-1, sem_key))
        u_c = u_n - u_n.mean(dim=1, keepdim=True)
        u_sel = F.embedding((i ^ j) + h_off, u_c.reshape(-1, 16))
        raw_left = (a.unsqueeze(-2) * k1_sel).sum(-1) * tau
        raw_right = (b.unsqueeze(-2) * k2_sel).sum(-1) * tau
        raw_term = (code.unsqueeze(-2) * u_sel).sum(-1)
        raw = raw_left + raw_right + sem_lambda * raw_term
        prob = raw.softmax(-1)
        if collect_sig:
            qd = F.linear(z.detach(), query_w.float()).reshape(-1, sem_heads, 2, sem_key).transpose(0, 1)
            ad, bd = F.normalize(qd, dim=-1, eps=1e-8).unbind(2)
            sig_query = torch.cat((ad, bd), 0)
        else:
            sig_query = None
    values = F.embedding(i * sem_side + j + offset, values_w)
    read = (prob[..., None] * values).sum(-2).transpose(0, 1).reshape(*h.shape[:-1], -1)
    read = F.rms_norm(read.float(), (read.size(-1),), read_w.float(), EPS)
    gate = F.linear(torch.cat((z, read), -1), gate_w, gate_b).float().sigmoid()
    out_val = _block_linear(read, out_w, out_s, has_out_shadow)
    with torch.no_grad():
        masses = valid.reshape(1, -1, 1).expand_as(i).reshape(i.size(0), -1).float()
        c0 = torch.zeros_like(b1).scatter_add_(1, i.flatten(1), masses)
        c1 = torch.zeros_like(b1).scatter_add_(1, j.flatten(1), masses)
        counts = torch.stack((c0, c1))
    return h + gate * out_val, counts, gate.detach(), a.detach(), sig_query


def _get_compiled_semantic(sem_heads, sem_side, sem_key, sem_lambda, collect_sig, has_out_shadow):
    key = (sem_heads, sem_side, sem_key, sem_lambda, collect_sig, has_out_shadow)
    fn = _COMPILED_SEM_CACHE.get(key)
    if fn is not None:
        return fn
    opts = {"triton.cudagraphs": False}

    def _sem_body(
        h, valid, pre_w, query_w, log_tau, read_w, out_w, out_s,
        gate_w, gate_b, b1, b2, offset, k1, k2, u, values_w,
    ):
        return _semantic_body_4key(
            h, valid, pre_w, query_w, log_tau, read_w, out_w, out_s,
            gate_w, gate_b, b1, b2, offset, k1, k2, u, values_w,
            sem_heads, sem_side, sem_key, sem_lambda, collect_sig, has_out_shadow, True,
        )

    compiled = torch.compile(_sem_body, dynamic=False, options=opts)
    _COMPILED_SEM_CACHE[key] = compiled
    return compiled


def _get_compiled_block(routed, is_first, bf16_fast, has_shadow, exp_transposed, heads, kv, head):
    key = (routed, is_first, bf16_fast, has_shadow, exp_transposed, heads, kv, head)
    fn = _COMPILED_BLOCK_CACHE.get(key)
    if fn is not None:
        return fn
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 32)
    flex_fn = _raw_flex_attention()
    use_shadow = bf16_fast and has_shadow
    n_rot = head // 4
    opts = {"triton.cudagraphs": False}

    def _block_body(
        x, rope_cos, rope_sin, mask, rel, valid, value0, value_logits,
        hc0_w, pre_w, canon0_w, q_w, kv_w, qn_w, kn_w, og_w, out_w,
        hc1_w, post_w, canon1_w, up_w, down_w,
        q_s, kv_s, og_s, out_s, up_s, down_s,
        router_w, router_bias, exp_up_w, exp_down_w, exp_up_s, exp_down_s,
    ):
        pre_h, controls0 = ops.triton_hc_read_rms(
            x, hc0_w, pre_w, eps=EPS, out_bf16=bf16_fast, bf16_proj=bf16_fast
        )
        z = ops.triton_canon_conv(pre_h, canon0_w, rel)
        q = _block_linear(z, q_w, q_s, use_shadow).unflatten(-1, (heads, head))
        k, v = _block_linear(z, kv_w, kv_s, use_shadow).unflatten(-1, (2, kv, head)).unbind(2)
        q_n = F.rms_norm(q.float(), (head,), qn_w.float(), EPS).to(v.dtype)
        k_n = F.rms_norm(k.float(), (head,), kn_w.float(), EPS).to(v.dtype)
        qa, qb = q_n.chunk(2, -1)
        q_rot = torch.cat(
            (qa[..., :n_rot] * rope_cos - qb[..., :n_rot] * rope_sin, qa[..., n_rot:],
             qb[..., :n_rot] * rope_cos + qa[..., :n_rot] * rope_sin, qb[..., n_rot:]),
            -1,
        ).to(v.dtype).transpose(1, 2)
        ka, kb = k_n.chunk(2, -1)
        k_rot = torch.cat(
            (ka[..., :n_rot] * rope_cos - kb[..., :n_rot] * rope_sin, ka[..., n_rot:],
             kb[..., :n_rot] * rope_cos + ka[..., :n_rot] * rope_sin, kb[..., n_rot:]),
            -1,
        ).to(v.dtype).transpose(1, 2)
        v_t = v.transpose(1, 2)
        if is_first:
            v_in = v_t
            value0_out = v_t
        else:
            mix = value_logits.sigmoid().to(v.dtype).view(1, -1, 1, 1)
            v_in = torch.lerp(v_t, value0, mix)
            value0_out = value0
        a = flex_fn(q_rot, k_rot, v_in, block_mask=mask, enable_gqa=True).transpose(1, 2)
        g = _block_linear(z, og_w, og_s, use_shadow)
        a_gated = a * g.sigmoid().unsqueeze(-1)
        att_out = _block_linear(a_gated.flatten(2), out_w, out_s, use_shadow)
        x, post_h, controls1 = ops.triton_hc_write_read_rms(
            x, controls0, att_out, hc1_w, post_w,
            eps=EPS, out_bf16=bf16_fast, bf16_proj=bf16_fast,
        )
        z = ops.triton_canon_conv(post_h, canon1_w, rel)
        u = _block_linear(z, up_w, up_s, use_shadow)
        delta = _block_linear(F.relu(u).square(), down_w, down_s, use_shadow)
        counts = None
        if routed:
            rows = z.flatten(0, 1)
            with torch.autocast(z.device.type, enabled=False):
                logits = F.linear(rows.float(), router_w.float())
                ranked = logits.detach() + router_bias
                first = ranked.argmax(-1, keepdim=True)
                second = ranked.scatter(1, first, -torch.inf).argmax(-1, keepdim=True)
                ids = torch.cat((first, second), 1)
                probs = logits.gather(1, ids).softmax(-1)
                valid_routes = valid.reshape(-1, 1).expand_as(ids).flatten().float()
                counts = torch.zeros_like(router_bias).scatter_add_(0, ids.flatten(), valid_routes)
            e = exp_up_w.size(0)
            flat = ids.flatten()
            e_counts = torch.zeros(e, device=z.device, dtype=torch.int32)
            e_counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
            order = flat.argsort(stable=True)
            sorted_rows = rows.index_select(0, order // 2)
            if use_shadow:
                up_use = _shadow_weight(exp_up_w, exp_up_s, exp_transposed)
                down_use = _shadow_weight(exp_down_w, exp_down_s, exp_transposed)
                s_rows = sorted_rows if sorted_rows.dtype == torch.bfloat16 else sorted_rows.to(torch.bfloat16)
                outputs = ops.grouped_relu2(s_rows, e_counts, up_use, down_use, pre_transposed=exp_transposed)
            else:
                dt = torch.bfloat16 if bf16_fast else sorted_rows.dtype
                outputs = ops.grouped_relu2(sorted_rows.to(dt), e_counts, exp_up_w.to(dt), exp_down_w.to(dt))
            unsorted = torch.empty_like(outputs).index_copy_(0, order, outputs).view(rows.size(0), 2, -1)
            routed_out = (2.0 * (probs[..., None] * unsorted.float()).sum(1)).reshape_as(z)
            delta = delta.float() + routed_out
        x = ops.triton_hc_write(x, controls1, delta)
        return x, value0_out, counts

    compiled = torch.compile(_block_body, dynamic=False, options=opts)
    _COMPILED_BLOCK_CACHE[key] = compiled
    return compiled


@lru_cache(maxsize=1)
def _compiled_ops():
    opts = {"triton.cudagraphs": False}

    def _qkv_prep(q, k, v, qn_w, kn_w, rope, value0, value_logits):
        q_n = F.rms_norm(q.float(), (q.size(-1),), qn_w.float(), EPS).to(v.dtype)
        k_n = F.rms_norm(k.float(), (k.size(-1),), kn_w.float(), EPS).to(v.dtype)
        co, si = rope
        qa, qb = q_n.chunk(2, -1)
        n = qa.size(-1)//2
        q_rot = torch.cat((qa[..., :n]*co - qb[..., :n]*si, qa[..., n:],
                           qb[..., :n]*co + qa[..., :n]*si, qb[..., n:]), -1).to(v.dtype).transpose(1, 2)
        ka, kb = k_n.chunk(2, -1)
        k_rot = torch.cat((ka[..., :n]*co - kb[..., :n]*si, ka[..., n:],
                           kb[..., :n]*co + ka[..., :n]*si, kb[..., n:]), -1).to(v.dtype).transpose(1, 2)
        v_t = v.transpose(1, 2)
        if value0 is None:
            return q_rot, k_rot, v_t, v_t
        mix = value_logits.sigmoid().to(v.dtype).view(1, -1, 1, 1)
        return q_rot, k_rot, torch.lerp(v_t, value0, mix), value0

    def _relu2(z):
        return F.relu(z).square()

    def _gate_mul(a, g):
        return a * g.sigmoid().unsqueeze(-1)

    def _depth_route(h, anchors, query, identity_logit, log_k_t):
        b, t, k, d = anchors.shape
        score = F.linear(anchors, query[None]).squeeze(-1)
        null = (identity_logit + log_k_t).expand(b, t, 1)
        weight = torch.cat((null, score), -1).softmax(-1)
        read = torch.bmm(weight[..., 1:].reshape(-1, 1, k), anchors.reshape(-1, k, d))
        scale = (h.square().mean(-1, keepdim=True) + EPS).sqrt()
        return h*weight[..., :1] + scale*read.reshape(b, t, d)

    def _route_combine(probs, values):
        return 2*(probs[..., None]*values.float()).sum(1)

    def _sem_select_scores(a, b, k1, k2, u, log_tau, b1, b2, side, sem_lambda):
        tau = log_tau.clamp(math.log(2.), math.log(32.)).exp()[:, None, None]
        k1_n = F.normalize(k1.float(), dim=-1)
        k2_n = F.normalize(k2.float(), dim=-1)
        u_n = F.normalize(u.float(), dim=-1)
        code = F.normalize(torch.cat((a[..., :8], b[..., :8]), -1), dim=-1)
        count = min(side, 8)
        with torch.no_grad():
            left_s = torch.bmm(a.detach().to(torch.bfloat16), k1_n.detach().to(torch.bfloat16).mT).float() * tau.detach()
            right_s = torch.bmm(b.detach().to(torch.bfloat16), k2_n.detach().to(torch.bfloat16).mT).float() * tau.detach()
            term_s = torch.bmm(code.detach().to(torch.bfloat16), u_n.detach().to(torch.bfloat16).mT).float()
            av, ai = (left_s + b1[:, None]).topk(count)
            bv, bi = (right_s + b2[:, None]).topk(count)
            score, pair = (av[..., :, None] + bv[..., None, :]).flatten(-2).topk(8)
            i = ai.gather(-1, pair // count)
            j = bi.gather(-1, pair % count)
            order = (score + sem_lambda * term_s.gather(-1, i ^ j)).topk(4).indices
            i, j = i.gather(-1, order), j.gather(-1, order)
        h_off = (torch.arange(a.size(0), device=a.device, dtype=i.dtype) * side)[:, None, None]
        k1_sel = F.embedding(i + h_off, k1_n.reshape(-1, k1_n.size(-1)))
        k2_sel = F.embedding(j + h_off, k2_n.reshape(-1, k2_n.size(-1)))
        u_c = u_n - u_n.mean(dim=1, keepdim=True)
        u_sel = F.embedding((i ^ j) + h_off, u_c.reshape(-1, 16))
        raw = ((a.unsqueeze(-2) * k1_sel).sum(-1) * tau
               + (b.unsqueeze(-2) * k2_sel).sum(-1) * tau
               + sem_lambda * (code.unsqueeze(-2) * u_sel).sum(-1))
        return i, j, raw.softmax(-1)

    def _rms_norm_bf16(h, w):
        return F.rms_norm(h.float(), (h.size(-1),), w.float(), EPS).to(torch.bfloat16)

    def _route_top2(rows, router_w, bias, valid):
        logits = F.linear(rows.float(), router_w.float())
        ranked = logits.detach() + bias
        first = ranked.argmax(-1, keepdim=True)
        second = ranked.scatter(1, first, -torch.inf).argmax(-1, keepdim=True)
        ids = torch.cat((first, second), 1)
        probs = logits.gather(1, ids).softmax(-1)
        valid_routes = valid.reshape(-1, 1).expand_as(ids).flatten().float()
        counts = torch.zeros_like(bias).scatter_add_(0, ids.flatten(), valid_routes)
        return ids, probs, counts

    def _stream_mix(streams):
        x0, x1 = streams.unbind(-2)
        return 0.6*x0 + 0.4*x1

    def _stream_update(streams, h, before):
        return streams + (h - before).unsqueeze(-2)

    def _engram_ids(a, b, x, bi, tri):
        out = []
        for i, size in enumerate((bi, tri)):
            sequence = (b, x) if i == 0 else (a, b, x)
            ids = [hash_ngram((a, x) if j == 3 else sequence, size, *salts) + j*size
                   for j, salts in enumerate(HASHES[i])]
            out.append(torch.stack(ids, -1))
        return out[0], out[1]

    def _anchor_rms(h):
        return F.rms_norm(h.float(), (h.size(-1),), eps=EPS)

    def _backout_final(streams, anchor_bank, beta, lam, final_w):
        x0, x1 = streams.unbind(-2)
        h = beta * x0 + (1.0 - beta) * x1
        rho = (h.square().mean(-1, keepdim=True) + EPS).sqrt()
        h = h - rho * (lam[:, None] * anchor_bank[..., 1:4, :]).sum(-2)
        return F.rms_norm(h.float(), (h.size(-1),), final_w.float(), EPS).to(h.dtype)

    def _backout_final_direct(streams, a1, a2, a3, beta, lam, final_w):
        x0, x1 = streams.unbind(-2)
        h = beta * x0 + (1.0 - beta) * x1
        rho = (h.square().mean(-1, keepdim=True) + EPS).sqrt()
        h = h - rho * (lam[0] * a1 + lam[1] * a2 + lam[2] * a3)
        return F.rms_norm(h.float(), (h.size(-1),), final_w.float(), EPS).to(h.dtype)

    depth_compiled = torch.compile(_depth_route, dynamic=True, options=opts)
    log_k_cache = {}

    def _depth_route_dispatch(h, anchors, query, identity_logit):
        k = int(anchors.size(2))
        key = (h.device, k)
        log_k_t = log_k_cache.get(key)
        if log_k_t is None:
            log_k_t = torch.tensor(math.log(k), dtype=torch.float32, device=h.device)
            log_k_cache[key] = log_k_t
        return depth_compiled(h, anchors, query, identity_logit, log_k_t)

    return (
        torch.compile(_qkv_prep, dynamic=False, options=opts),
        torch.compile(_relu2, dynamic=False, options=opts),
        torch.compile(_gate_mul, dynamic=False, options=opts),
        _depth_route_dispatch,
        torch.compile(_route_combine, dynamic=False, options=opts),
        torch.compile(_sem_select_scores, dynamic=False, options=opts),
        torch.compile(_rms_norm_bf16, dynamic=False, options=opts),
        torch.compile(_route_top2, dynamic=False, options=opts),
        torch.compile(_stream_mix, dynamic=False, options=opts),
        torch.compile(_stream_update, dynamic=False, options=opts),
        torch.compile(_engram_ids, dynamic=False, options=opts),
        torch.compile(_anchor_rms, dynamic=False, options=opts),
        torch.compile(_backout_final, dynamic=False, options=opts),
        torch.compile(_backout_final_direct, dynamic=False, options=opts),
    )


class MHC2(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = matrix(2*c.d, 4, std=0.003)
        self.fast = c.blackwell_triton

    def forward(self, streams):
        if self.fast and streams.is_cuda:
            return ops.triton_hc_read(streams, self.proj.weight)
        z = streams.flatten(-2)
        logits = self.proj(F.rms_norm(z, (z.size(-1),), eps=EPS)).float()
        mixing, read, w0, w1 = logits.split(1, -1)
        p, a = (mixing+3).sigmoid(), read.sigmoid()
        controls = p, 2*(w0+0.2).sigmoid(), 2*(w1-0.2).sigmoid()
        x0, x1 = streams.unbind(-2)
        return a*x0 + (1-a)*x1, controls

    def write(self, streams, controls, delta):
        if self.fast and streams.is_cuda:
            return ops.triton_hc_write(streams, controls, delta)
        p, w0, w1 = controls
        x0, x1 = streams.unbind(-2)
        return torch.stack((p*x0 + (1-p)*x1 + w0*delta,
                            (1-p)*x0 + p*x1 + w1*delta), -2)


class CanonConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        taps = torch.zeros(4, c.d)
        taps[0].fill_(1)
        self.weight = nn.Parameter(taps)
        self.fast = c.blackwell_triton

    def forward(self, x, rel):
        if self.fast and x.is_cuda:
            return ops.triton_canon_conv(x, self.weight, rel)
        history = F.pad(x, (0, 0, 3, 0))
        out = x*self.weight[0]
        for lag in (1, 2, 3):
            previous = history[:, 3-lag:3-lag+x.size(1)]
            out = out + torch.where(rel[..., None] >= lag, previous, 0.)*self.weight[lag]
        return out


class DepthRoute(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.query = nn.Parameter(torch.randn(c.d)*(0.1/math.sqrt(c.d)))
        self.identity_logit = nn.Parameter(torch.tensor(2.2))
        self.value_logits = nn.Parameter(torch.full((c.kv,), -1.5))

    def forward_anchors(self, h, anchors):
        with torch.autocast(h.device.type, enabled=False):
            if 1 <= len(anchors) <= 5 and h.is_cuda and ops.HAS_TRITON:
                return ops.triton_depth_route(h, anchors, self.query, self.identity_logit, eps=EPS)
            return self.forward(h, torch.stack(anchors, -2))

    def forward(self, h, anchors):
        with torch.autocast(h.device.type, enabled=False):
            if h.is_cuda and ops.HAS_TRITON:
                k = int(anchors.size(2))
                if 1 <= k <= 5:
                    return ops.triton_depth_route(
                        h, anchors.unbind(-2), self.query, self.identity_logit, eps=EPS
                    )
                return _compiled_ops()[3](h, anchors, self.query, self.identity_logit)
            b, t, k, d = anchors.shape
            score = F.linear(anchors, self.query[None]).squeeze(-1)
            null = (self.identity_logit + math.log(k)).expand(b, t, 1)
            weight = torch.cat((null, score), -1).softmax(-1)
            read = torch.bmm(weight[..., 1:].reshape(-1, 1, k), anchors.reshape(-1, k, d))
            scale = (h.square().mean(-1, keepdim=True) + EPS).sqrt()
            return h*weight[..., :1] + scale*read.reshape(b, t, d)


def hash_ngram(tokens, modulus, salt, mult, mix):
    # Signed int64 arithmetic stays below 2**62 even at the largest mix constant.
    h = tokens[0].long() ^ salt
    for j, token in enumerate(tokens[1:], 1):
        h = (h*mult + token + 9176*j) % 2147483647
    h = ((h ^ (h >> 16))*mix) % 2147483647
    return (h ^ (h >> 13)) % modulus


class SkipHashEngram(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tables = nn.ModuleList(nn.Embedding(4*n, c.mem//4) for n in (c.bi, c.tri))
        self.gates = nn.ModuleList(nn.Linear(c.d + 2*c.mem, 1) for _ in c.static_layers)
        self.out = nn.ModuleList(matrix(2*c.mem, c.d) for _ in c.static_layers)
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.02)
        for gate in self.gates:
            nn.init.constant_(gate.bias, -2.)
        self.register_buffer("drop_buf", torch.tensor(c.dropout), persistent=False)

    def forward(self, a, b, x):
        if x.is_cuda and ops.HAS_TRITON and self.c.blackwell_triton and self.training:
            id0, id1 = _compiled_ops()[10](a, b, x, self.c.bi, self.c.tri)
            features = [self.tables[0](id0).flatten(-2), self.tables[1](id1).flatten(-2)]
        else:
            features = []
            for i, size in enumerate((self.c.bi, self.c.tri)):
                sequence = (b, x) if i == 0 else (a, b, x)
                ids = [hash_ngram((a, x) if j == 3 else sequence, size, *salts) + j*size
                       for j, salts in enumerate(HASHES[i])]
                features.append(self.tables[i](torch.stack(ids, -1)).flatten(-2))
        out = torch.cat(features, -1)
        if self.training:
            out = out * (torch.rand(len(x), 1, 1, device=x.device) >= self.drop_buf)
        return out

    def inject(self, h, memory, index):
        lin = self.out[index]
        out_s = getattr(lin, "_shadow_w", None)
        if self.c.blackwell_triton and h.is_cuda and ops.HAS_TRITON and self.training:
            use_shadow = _use_bf16_shadow(memory, out_s)
            return _get_compiled_engram_inject(use_shadow)(
                h, memory, self.gates[index].weight, self.gates[index].bias, lin.weight, out_s
            )
        gate = self.gates[index](torch.cat((h, memory), -1)).float().sigmoid()
        return h + gate * _shadow_linear(memory, lin.weight, out_s)


@torch.no_grad()
def commit_load(counts, bias, ema, rate=0.025, *, gentle_floor=False):
    """One loss-free update from the successful global batch, never per microbatch."""
    count = counts.float()
    total = count.sum(-1, keepdim=True)
    relative = (bias.size(-1)*count / total.clamp_min(1) - 1).clamp(-1, 4)
    ema.lerp_(relative, 0.15*(total > 0).float())
    if rate <= 0.:
        return
    if gentle_floor:
        b_std = bias.float().std(dim=-1, keepdim=True, correction=0)
        eff_rate = torch.where(b_std < 0.8, (0.012 / 0.025) * rate, rate)
    else:
        eff_rate = rate
    updated = bias - eff_rate*(2*ema).tanh()
    bias.copy_(torch.where(total > 0, (updated - updated.mean(-1, keepdim=True)).clamp(-6, 6), bias))


class SharedSemBank(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, n, k = c.sem_heads, c.sem_side, c.sem_key
        self.k1 = nn.Parameter(torch.randn(h, n, k)/math.sqrt(k))
        self.k2 = nn.Parameter(torch.randn(h, n, k)/math.sqrt(k))
        self.u = nn.Parameter(torch.randn(h, n, 16)/4)
        self.values = nn.Embedding(h*n*n, c.sem_value)
        nn.init.normal_(self.values.weight, std=0.02)


class Semantic(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        h, n, k, v = c.sem_heads, c.sem_side, c.sem_key, c.sem_value
        self.pre = norm(c.d)
        self.query = matrix(c.d, 2*h*k)
        self.log_tau = nn.Parameter(torch.full((h,), math.log(8.)))
        self.read = norm(h*v)
        self.out = matrix(h*v, c.d, std=0.02/math.sqrt(2*c.layers))
        self.gate = nn.Linear(c.d+h*v, 1)
        nn.init.normal_(self.gate.weight, std=0.01)
        nn.init.constant_(self.gate.bias, -0.3)
        for key in ("b1", "b2", "ema1", "ema2"):
            self.register_buffer(key, torch.zeros(h, n))
        self.register_buffer("offset", torch.arange(h)[:, None, None]*n*n, persistent=False)

    def spheres(self, z):
        q = self.query(z).reshape(-1, self.c.sem_heads, 2, self.c.sem_key).transpose(0, 1)
        return F.normalize(q, dim=-1, eps=1e-8).unbind(2)

    def select(self, left, right, term):
        # Retrieve the top 8 additive pairs before applying the LatinXOR correction.
        side = self.c.sem_side
        count = min(side, 8)
        with torch.no_grad():
            a, ai = (left + self.b1[:, None]).topk(count)
            b, bi = (right + self.b2[:, None]).topk(count)
            score, pair = (a[..., :, None] + b[..., None, :]).flatten(-2).topk(8)
            i = ai.gather(-1, pair//count)
            j = bi.gather(-1, pair % count)
            order = (score + self.c.sem_lambda*term.gather(-1, i ^ j)).topk(4).indices
            i, j = i.gather(-1, order), j.gather(-1, order)
        raw = left.gather(-1, i) + right.gather(-1, j) + self.c.sem_lambda*term.gather(-1, i ^ j)
        return i, j, raw.softmax(-1)

    def forward(self, h, bank, valid, collect_sig):
        out_s = getattr(self.out, "_shadow_w", None)
        if h.is_cuda and ops.HAS_TRITON and self.c.blackwell_triton:
            use_shadow = _use_bf16_shadow(h, out_s)
            if self.training:
                fn = _get_compiled_semantic(
                    self.c.sem_heads, self.c.sem_side, self.c.sem_key, self.c.sem_lambda,
                    bool(collect_sig), bool(use_shadow),
                )
                return fn(
                    h, valid, self.pre.weight, self.query.weight, self.log_tau,
                    self.read.weight, self.out.weight, out_s,
                    self.gate.weight, self.gate.bias, self.b1, self.b2, self.offset,
                    bank.k1, bank.k2, bank.u, bank.values.weight,
                )
            bf16_shortlist = (torch.is_autocast_enabled("cuda")
                              and torch.get_autocast_dtype("cuda") == torch.bfloat16)
            return _semantic_body_4key(
                h, valid, self.pre.weight, self.query.weight, self.log_tau,
                self.read.weight, self.out.weight, out_s,
                self.gate.weight, self.gate.bias, self.b1, self.b2, self.offset,
                bank.k1, bank.k2, bank.u, bank.values.weight,
                self.c.sem_heads, self.c.sem_side, self.c.sem_key, self.c.sem_lambda,
                bool(collect_sig), bool(use_shadow), bf16_shortlist,
            )
        with torch.autocast(h.device.type, enabled=False):
            z = self.pre(h.float())
            a, b = self.spheres(z)
            tau = self.log_tau.clamp(math.log(2.), math.log(32.)).exp()[:, None, None]
            left = torch.bmm(a, F.normalize(bank.k1, dim=-1).mT)*tau
            right = torch.bmm(b, F.normalize(bank.k2, dim=-1).mT)*tau
            code = F.normalize(torch.cat((a[..., :8], b[..., :8]), -1), dim=-1)
            term = torch.bmm(code, F.normalize(bank.u, dim=-1).mT)
            i, j, prob = self.select(left, right, term - term.mean(-1, keepdim=True))
            # The auxiliary loss updates only the query matrix at this site.
            query = torch.cat(self.spheres(z.detach()), 0) if collect_sig else None
        values = bank.values(i*self.c.sem_side + j + self.offset)
        read = (prob[..., None]*values).sum(-2).transpose(0, 1).reshape(*h.shape[:-1], -1)
        read = self.read(read)
        gate = self.gate(torch.cat((z, read), -1)).float().sigmoid()
        with torch.no_grad():
            masses = valid.reshape(1, -1, 1).expand_as(i).reshape(i.size(0), -1).float()
            counts = torch.stack([torch.zeros_like(self.b1).scatter_add_(1, idx.flatten(1), masses)
                                  for idx in (i, j)])
        return h + gate*_shadow_linear(read, self.out.weight, out_s), counts, gate.detach(), a.detach(), query



def routed_values(x, ids, up, down, fast, *, up_shadow=None, down_shadow=None, shadow_transposed=False):
    """Stable dropless dispatch. No capacity clipping, even under complete collapse."""
    e = up.size(0)
    flat = ids.flatten()
    use_shadow = up_shadow is not None and down_shadow is not None and _use_bf16_shadow(x, up_shadow)
    dtype = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x.dtype
    allow_fast_moe = fast and x.is_cuda and (
        use_shadow or dtype == torch.bfloat16 or torch.backends.cuda.matmul.allow_tf32
    )
    if allow_fast_moe:
        counts = torch.zeros(e, device=x.device, dtype=torch.int32)
        counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
        order = flat.argsort(stable=True)
        rows = x.index_select(0, order//2)
        if use_shadow:
            up_w = _shadow_weight(up, up_shadow, shadow_transposed)
            down_w = _shadow_weight(down, down_shadow, shadow_transposed)
            r_bf = rows if rows.dtype == torch.bfloat16 else rows.to(torch.bfloat16)
            outputs = ops.grouped_relu2(r_bf, counts, up_w, down_w, pre_transposed=shadow_transposed)
        else:
            outputs = ops.grouped_relu2(rows.to(dtype), counts, up.to(dtype), down.to(dtype))
        unsorted = torch.empty_like(outputs).index_copy_(0, order, outputs)
        return unsorted.view(len(x), 2, -1)
    if x.is_cuda and len(x) <= 64:
        # Device-only vectorized path for small CUDA batches (e.g. decode) without host syncs.
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        if use_shadow:
            up_src = _shadow_weight(up, up_shadow, shadow_transposed)
            down_src = _shadow_weight(down, down_shadow, shadow_transposed)
            if shadow_transposed:
                up_src = up_src.transpose(1, 2)
                down_src = down_src.transpose(1, 2)
            up_sel = up_src.index_select(0, flat)
            down_sel = down_src.index_select(0, flat)
            x_rep = x.to(torch.bfloat16).repeat_interleave(2, dim=0).unsqueeze(-1)
        else:
            up_sel = up.index_select(0, flat).to(dtype)
            down_sel = down.index_select(0, flat).to(dtype)
            x_rep = x.to(dtype).repeat_interleave(2, dim=0).unsqueeze(-1)
        middle = F.relu(torch.bmm(up_sel, x_rep)).square()
        outputs = torch.bmm(down_sel, middle).squeeze(-1)
        return outputs.view(len(x), 2, -1)
    counts = torch.zeros(e, device=x.device, dtype=torch.int32)
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    order = flat.argsort(stable=True)
    rows = x.index_select(0, order//2)
    if use_shadow:
        up_w = _shadow_weight(up, up_shadow, shadow_transposed)
        down_w = _shadow_weight(down, down_shadow, shadow_transposed)
        if shadow_transposed:
            up_w = up_w.transpose(1, 2)
            down_w = down_w.transpose(1, 2)
        rows = rows if rows.dtype == torch.bfloat16 else rows.to(torch.bfloat16)
    else:
        up_w, down_w = up, down
    # Fixed row alignment keeps small CPU GEMMs independent of other tokens' routing.
    outputs = []
    for i, group in enumerate(rows.split(counts.tolist())):
        aligned = F.pad(group, (0, 0, 0, -len(group) % 16))
        middle = F.relu(F.linear(aligned, up_w[i])).square()
        outputs.append(F.linear(middle, down_w[i])[:len(group)])
    outputs = torch.cat(outputs, 0)
    unsorted = torch.empty_like(outputs).index_copy_(0, order, outputs)
    return unsorted.view(len(x), 2, -1)


class RoutedExperts(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fast = c.blackwell_triton
        self.up = nn.Parameter(torch.empty(c.experts, c.expert_width, c.d))
        self.down = nn.Parameter(torch.empty(c.experts, c.d, c.expert_width))
        nn.init.uniform_(self.up, -1/math.sqrt(c.d), 1/math.sqrt(c.d))
        nn.init.normal_(self.down, std=0.02/math.sqrt(2*c.layers))
        self.router = matrix(c.d, c.experts, std=0.001)
        self.register_buffer("bias", torch.zeros(c.experts))
        self.register_buffer("ema", torch.zeros(c.experts))

    def forward(self, z, valid):
        rows = z.flatten(0, 1)
        with torch.autocast(z.device.type, enabled=False):
            if self.fast and z.is_cuda and ops.HAS_TRITON and self.training and not self.router._forward_hooks:
                ids, probs, counts = _compiled_ops()[7](rows, self.router.weight, self.bias, valid)
            else:
                logits = self.router(rows.float())
                ranked = logits.detach() + self.bias
                first = ranked.argmax(-1, keepdim=True)
                second = ranked.scatter(1, first, -torch.inf).argmax(-1, keepdim=True)
                ids = torch.cat((first, second), 1)
                probs = logits.gather(1, ids).softmax(-1)
                valid_routes = valid.reshape(-1, 1).expand_as(ids).flatten().float()
                counts = torch.zeros_like(self.bias).scatter_add_(0, ids.flatten(), valid_routes)
        values = routed_values(
            rows, ids, self.up, self.down, self.fast,
            up_shadow=getattr(self, "_shadow_up", None),
            down_shadow=getattr(self, "_shadow_down", None),
            shadow_transposed=bool(getattr(self, "_shadow_transposed", False)),
        )
        if self.fast and z.is_cuda and ops.HAS_TRITON and self.training:
            routed = _compiled_ops()[4](probs, values)
        else:
            routed = 2*(probs[..., None]*values.float()).sum(1)
        return routed.reshape_as(z), counts


class Transformer(nn.Module):
    """Shared GQA and ReLU-squared projections for trunk blocks and the plain draft."""

    def __init__(self, c, width):
        super().__init__()
        self.c = c
        d = c.d
        self.pre, self.post = norm(d), norm(d)
        self.qn, self.kn = norm(c.head), norm(c.head)
        self.q, self.kv = matrix(d, d), matrix(d, 2*c.kv*c.head)
        std = 0.02/math.sqrt(2*c.layers)
        self.out = matrix(d, d, std)
        self.up, self.down = matrix(d, width), matrix(width, d, std)

    def attention(self, z, rope, layout, value0=None, value_logits=None):
        c = self.c
        q = _shadow_linear(z, self.q.weight, getattr(self.q, "_shadow_w", None)).unflatten(-1, (c.heads, c.head))
        k, v = _shadow_linear(z, self.kv.weight, getattr(self.kv, "_shadow_w", None)).unflatten(-1, (2, c.kv, c.head)).unbind(2)
        if c.blackwell_triton and z.is_cuda and ops.HAS_TRITON and self.training and z.numel() >= 1024 * c.d:
            q, k, v, value0 = _compiled_ops()[0](
                q, k, v, self.qn.weight, self.kn.weight, rope, value0, value_logits
            )
        else:
            q = rotate(self.qn(q.float()).to(v.dtype), rope).transpose(1, 2)
            k = rotate(self.kn(k.float()).to(v.dtype), rope).transpose(1, 2)
            v = v.transpose(1, 2)
            if value0 is None:
                value0 = v
            else:
                mix = value_logits.sigmoid().to(v.dtype).view(1, -1, 1, 1)
                v = torch.lerp(v, value0, mix)
        run, mask = layout
        if run == "causal":
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        elif run is None:
            copies = c.heads//c.kv
            a = F.scaled_dot_product_attention(q, k.repeat_interleave(copies, 1),
                                               v.repeat_interleave(copies, 1), attn_mask=mask)
        else:
            a = run(q, k, v, block_mask=mask, enable_gqa=True)
        return a.transpose(1, 2), value0

    def mlp(self, z):
        u = _shadow_linear(z, self.up.weight, getattr(self.up, "_shadow_w", None))
        act = (_compiled_ops()[1](u)
               if (self.c.blackwell_triton and z.is_cuda and ops.HAS_TRITON
                   and self.training and z.numel() >= 1024 * self.c.d)
               else F.relu(u).square())
        return _shadow_linear(act, self.down.weight, getattr(self.down, "_shadow_w", None))

    def forward(self, h, rope, layout):
        a, _ = self.attention(self.pre(h), rope, layout)
        h = h + _shadow_linear(a.flatten(2), self.out.weight, getattr(self.out, "_shadow_w", None))
        return h + self.mlp(self.post(h))


class Block(Transformer):
    def __init__(self, c, routed):
        super().__init__(c, c.shared if routed else c.ff)
        self.canon = nn.ModuleList(CanonConv(c) for _ in range(2))
        self.hc = nn.ModuleList(MHC2(c) for _ in range(2))
        self.output_gate = matrix(c.d, c.heads)
        self.experts = RoutedExperts(c) if routed else None

    def forward(self, x, rope, layout, rel, valid, value0, value_logits):
        run, mask = layout
        bf16_fast = (self.c.blackwell_triton and x.is_cuda
                     and torch.is_autocast_enabled("cuda")
                     and torch.get_autocast_dtype("cuda") == torch.bfloat16)
        if (self.c.blackwell_triton and x.is_cuda and ops.HAS_TRITON
                and self.training and run is not None and run != "causal"
                and not (self.experts is not None and self.experts.router._forward_hooks)):
            q_s = getattr(self.q, "_shadow_w", None)
            kv_s = getattr(self.kv, "_shadow_w", None)
            og_s = getattr(self.output_gate, "_shadow_w", None)
            out_s = getattr(self.out, "_shadow_w", None)
            up_s = getattr(self.up, "_shadow_w", None)
            down_s = getattr(self.down, "_shadow_w", None)
            if self.experts is not None:
                router_w, router_bias = self.experts.router.weight, self.experts.bias
                exp_up_w, exp_down_w = self.experts.up, self.experts.down
                exp_up_s = getattr(self.experts, "_shadow_up", None)
                exp_down_s = getattr(self.experts, "_shadow_down", None)
                exp_transposed = bool(getattr(self.experts, "_shadow_transposed", False))
                has_shadow = (q_s is not None and q_s.device == x.device
                              and exp_up_s is not None and exp_down_s is not None)
            else:
                router_w = router_bias = exp_up_w = exp_down_w = exp_up_s = exp_down_s = None
                exp_transposed = False
                has_shadow = q_s is not None and q_s.device == x.device
            fn = _get_compiled_block(
                self.experts is not None, value0 is None, bf16_fast, has_shadow,
                exp_transposed, self.c.heads, self.c.kv, self.c.head,
            )
            return fn(
                x, rope[0], rope[1], mask, rel, valid, value0, value_logits,
                self.hc[0].proj.weight, self.pre.weight, self.canon[0].weight,
                self.q.weight, self.kv.weight, self.qn.weight, self.kn.weight,
                self.output_gate.weight, self.out.weight,
                self.hc[1].proj.weight, self.post.weight, self.canon[1].weight,
                self.up.weight, self.down.weight,
                q_s, kv_s, og_s, out_s, up_s, down_s,
                router_w, router_bias, exp_up_w, exp_down_w, exp_up_s, exp_down_s,
            )
        if self.c.blackwell_triton and x.is_cuda and ops.HAS_TRITON:
            pre_h, controls = ops.triton_hc_read_rms(
                x, self.hc[0].proj.weight, self.pre.weight, eps=EPS, out_bf16=bf16_fast
            )
        else:
            h, controls = self.hc[0](x)
            pre_h = self.pre(h)
        z = self.canon[0](pre_h, rel)
        a, value0 = self.attention(z, rope, layout, value0, value_logits)
        g = _shadow_linear(z, self.output_gate.weight, getattr(self.output_gate, "_shadow_w", None))
        a = _compiled_ops()[2](a, g) if (bf16_fast and ops.HAS_TRITON and self.training) else a * g.sigmoid().unsqueeze(-1)
        att_out = _shadow_linear(a.flatten(2), self.out.weight, getattr(self.out, "_shadow_w", None))
        if self.c.blackwell_triton and x.is_cuda and ops.HAS_TRITON:
            x, post_h, controls = ops.triton_hc_write_read_rms(
                x, controls, att_out, self.hc[1].proj.weight, self.post.weight,
                eps=EPS, out_bf16=bf16_fast,
            )
        else:
            x = self.hc[0].write(x, controls, att_out)
            h, controls = self.hc[1](x)
            post_h = self.post(h)
        z = self.canon[1](post_h, rel)
        delta, counts = self.mlp(z), None
        if self.experts is not None:
            routed, counts = self.experts(z, valid)
            delta = delta.float() + routed
        return self.hc[1].write(x, controls, delta), value0, counts


class MTP(nn.Module):
    """One joint proposal. h[s-1] and the known token x[s] predict y[s]."""

    def __init__(self, c):
        super().__init__()
        self.hn, self.en = norm(c.d), norm(c.d)
        self.fuse = matrix(2*c.d, c.d)
        self.block = Transformer(c, c.ff)
        self.final = norm(c.d)

    def forward(self, hidden, embedding, rel, rope, layout):
        previous = F.pad(hidden[:, :-1], (0, 0, 1, 0)).masked_fill(rel[..., None] == 0, 0.)
        x = self.fuse(torch.cat((self.hn(previous), self.en(embedding)), -1))
        return self.final(self.block(x, rope, layout))


class Witness(nn.Module):
    def __init__(self, credit, trust):
        super().__init__()
        self.credit = nn.Parameter(torch.tensor(credit))
        self.trust = nn.Parameter(torch.tensor(trust))


class DualCopyDoc(nn.Module):
    """N4 weight contract. FlashWitness and ConfidenceGuard live in the fused operators."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q, self.k, self.v = (matrix(c.d, 64) for _ in range(3))
        self.qn_w = nn.Parameter(torch.ones(2, 32))
        self.kn_w = nn.Parameter(torch.ones(2, 32))
        self.log_scale = nn.Parameter(torch.zeros(2))
        self.beta1 = nn.Parameter(torch.tensor([1.5, 0.25]))
        self.beta2 = nn.Parameter(torch.tensor([2., 0.25]))
        self.witness = nn.ModuleList((Witness(0.6, 0.35), Witness(0.2, 0.15)))
        self.gate = nn.Linear(c.d+65, 1)
        nn.init.normal_(self.gate.weight, std=0.01)
        nn.init.constant_(self.gate.bias, -2.)
        self.confidence = nn.Parameter(torch.tensor(-0.35))
        self.head_ctrl = nn.Linear(c.d, 4)
        nn.init.zeros_(self.head_ctrl.weight)
        nn.init.zeros_(self.head_ctrl.bias)
        self.w_sharp = nn.Parameter(torch.zeros(2))
        self.u_cmp = nn.Parameter(torch.zeros(3))
        self.self_bias_1 = nn.Parameter(torch.tensor(0.))
        self.dropout = c.pointer_dropout
        self.register_buffer("drop_buf", torch.tensor(c.pointer_dropout), persistent=False)

    @staticmethod
    def _rms_head(x, weight):
        return F.rms_norm(x.float(), (32,), eps=EPS)*weight.float()

    def forward(self, h, x, prev2, prev, docs, y):
        return flash.apply_flash_dual_copydoc(
            self, h, x, prev2, prev, doc_id=docs, y=y, bos_id=BOS,
            missing_id=self.c.vocab, use_triton=x.is_cuda,
            compile_prep=self.c.blackwell_triton and h.is_cuda and flash.HAS_TRITON and self.training,
        )


@torch.no_grad()
def geometry(queries, gates, anchors, ids, stride=1):
    """Raw query participation ratios, mean energy of anchors and adjacent cosines."""
    mask = ids.ne(BOS).flatten()[::stride].float()
    count = mask.sum().clamp_min(1.)
    with torch.autocast(ids.device.type, enabled=False):
        prs, cones, cosines = [], [], []
        for q in queries:
            q = q[:, ::stride]
            gram = torch.bmm(q.mT, q*mask[None, :, None])
            prs.append(gram.diagonal(dim1=-2, dim2=-1).sum(-1).square()
                       / gram.square().sum((-1, -2)).clamp_min(1e-12))
        prev = None
        for anchor in anchors:
            x = anchor.flatten(0, 1)[::stride]
            mean = (x*mask[:, None]).sum(0)/count
            energy = (x.square().sum(-1)*mask).sum()/count
            cones.append(mean.square().sum()/energy.clamp_min(1e-12))
            if prev is not None:
                cosines.append((F.cosine_similarity(prev, x)*mask).sum()/count)
            prev = x
        return dict(sem_pr=torch.stack(prs), sem_gate=torch.stack([
            (g.flatten()[::stride]*mask).sum()/count for g in gates
        ]), depth_cone=torch.stack(cones), depth_cos=torch.stack(cosines))



class Kora510M(nn.Module):
    def __init__(self, c=None):
        super().__init__()
        self.c = c = c or Config510M()
        self.emb = nn.Embedding(c.vocab, c.d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList(Block(c, i in c.sites) for i in range(c.layers))
        self.depth = nn.ModuleDict({str(i): DepthRoute(c) for i in range(1, c.layers)})
        self.memory = SkipHashEngram(c)
        self.bank = SharedSemBank(c)
        self.semantic = nn.ModuleDict({str(i): Semantic(c) for i in c.readers})
        self.backout_lam = nn.Parameter(torch.zeros(3))
        self.backout_beta = nn.Parameter(torch.tensor(0.6))
        self.final = norm(c.d)
        self.pointer = DualCopyDoc(c)
        self.mtp = MTP(c) if c.enable_mtp else None
        self.mtp_only = False
        self.ce = flash.FusedLinearCopyCE(c.chunk_tokens, auto_chunk=c.blackwell_triton)
        self.sigreg = MaskedSIGReg(knots=E2_KNOTS) if c.sigreg != "off" else None
        self._bf16_shadow = {}
        self._bf16_shadow_plan = None
        phase = torch.arange(c.context, dtype=torch.float32)[:, None] * (
            c.theta ** (-torch.arange(0, c.head//2, 2, dtype=torch.float32)/c.head))
        self.register_buffer("rope", torch.stack((phase.cos(), phase.sin())), persistent=False)
        self.register_buffer("anchor_buf", torch.tensor(c.base_anchor), persistent=False)
        self.register_buffer("sigreg_scale", torch.tensor(1.), persistent=False)
        self.register_buffer(
            "e2_lambda",
            torch.tensor(E2_LAM_MAX if c.sigreg in ("e2", "e2_depth") else 0., dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "reader_gate_ema",
            torch.full((len(c.readers),), 0.015, dtype=torch.float32),
            persistent=False,
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        res = super().load_state_dict(state_dict, strict=strict, assign=assign)
        if self._bf16_shadow:
            trans = self._bf16_shadow_plan[1] if self._bf16_shadow_plan is not None else None
            if assign:
                self._bf16_shadow_plan = None
            self.refresh_bf16_shadow(force=self.emb.weight.device.type != "cuda", transpose_experts=trans)
        return res

    @torch.no_grad()
    def clear_bf16_shadow(self):
        """Release non-parameter BF16 weight shadows and reset shadow pointers."""
        self._bf16_shadow.clear()
        self._bf16_shadow_plan = None
        for block in self.layers:
            for name in ("q", "kv", "out", "up", "down", "output_gate"):
                getattr(block, name)._shadow_w = None
            if block.experts is not None:
                block.experts._shadow_up = None
                block.experts._shadow_down = None
                block.experts._shadow_transposed = False
        for lin in self.memory.out:
            lin._shadow_w = None
        for reader in self.semantic.values():
            reader.out._shadow_w = None

    @torch.no_grad()
    def refresh_bf16_shadow(self, *, force=False, transpose_experts=None):
        """Refresh fixed-address BF16 shadows in-place without touching state_dict or parameters."""
        if self.emb.weight.is_meta:
            return
        dev = self.emb.weight.device
        plan = self._bf16_shadow_plan
        if (plan is not None and plan[0] == dev
                and (transpose_experts is None or plan[1] == bool(transpose_experts))):
            _, use_t, dense_dst, dense_src, expert_dst, expert_src = plan
            if dense_dst:
                torch._foreach_copy_(dense_dst, dense_src)
            if expert_dst:
                if use_t:
                    for dst, src in zip(expert_dst, expert_src, strict=True):
                        ops.triton_transpose_cast_bf16(src, dst)
                else:
                    torch._foreach_copy_(expert_dst, expert_src)
            return
        if not force and (not self.c.blackwell_triton or dev.type != "cuda"):
            return
        use_t = ops._supports_native_grouped_mm(dev) if transpose_experts is None else bool(transpose_experts)
        self._bf16_shadow.clear()
        dense_dst, dense_src = [], []
        expert_dst, expert_src = [], []

        def _bind_linear(key, lin):
            buf = torch.empty(lin.weight.shape, dtype=torch.bfloat16, device=dev)
            self._bf16_shadow[key] = buf
            lin._shadow_w = buf
            dense_dst.append(buf)
            dense_src.append(lin.weight.detach())

        for i, block in enumerate(self.layers):
            for name in ("q", "kv", "out", "up", "down", "output_gate"):
                _bind_linear(f"layers.{i}.{name}.weight", getattr(block, name))
            if block.experts is not None:
                exp = block.experts
                up_shape = (exp.up.size(0), exp.up.size(2), exp.up.size(1)) if use_t else tuple(exp.up.shape)
                down_shape = (exp.down.size(0), exp.down.size(2), exp.down.size(1)) if use_t else tuple(exp.down.shape)
                up_buf = torch.empty(up_shape, dtype=torch.bfloat16, device=dev)
                down_buf = torch.empty(down_shape, dtype=torch.bfloat16, device=dev)
                self._bf16_shadow[f"layers.{i}.experts.up"] = up_buf
                self._bf16_shadow[f"layers.{i}.experts.down"] = down_buf
                exp._shadow_up = up_buf
                exp._shadow_down = down_buf
                exp._shadow_transposed = use_t
                expert_dst.extend((up_buf, down_buf))
                expert_src.extend((exp.up.detach(), exp.down.detach()))
        for k, lin in enumerate(self.memory.out):
            _bind_linear(f"memory.out.{k}.weight", lin)
        for k, reader in self.semantic.items():
            _bind_linear(f"semantic.{k}.out.weight", reader.out)
        self._bf16_shadow_plan = (dev, use_t, dense_dst, dense_src, expert_dst, expert_src)
        if dense_dst:
            torch._foreach_copy_(dense_dst, dense_src)
        if expert_dst:
            if use_t:
                for dst, src in zip(expert_dst, expert_src, strict=True):
                    ops.triton_transpose_cast_bf16(src, dst)
            else:
                torch._foreach_copy_(expert_dst, expert_src)

    def e2_group_weights(self):
        """Stop-grad active-gate reader weights normalized to sum to 1 across 2*H groups/reader."""
        w_r = (self.reader_gate_ema / 0.015).clamp(0.20, 1.50).detach()
        w_norm = w_r / w_r.sum().clamp_min(1e-8)
        per_reader = 2 * self.c.sem_heads
        return (w_norm / float(per_reader)).repeat_interleave(per_reader)

    def freeze_for_mtp(self):
        if self.mtp is None or self.sigreg is not None:
            raise ValueError("Frozen-target training requires MTP and disabled SIGReg")
        self.mtp_only = True
        self.requires_grad_(False)
        self.mtp.requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.mtp_only and mode:
            for name, child in self.named_children():
                if name != "mtp":
                    child.eval()
        return self

    def features(self, x, valid=None, *, diagnostics=False, taps=False):
        c = self.c
        if x.ndim != 2 or not 1 <= x.size(1) <= c.context:
            raise ValueError("Expected token IDs [B,T] within the configured context")
        if x.is_cuda and c.blackwell_triton and not (ops.HAS_TRITON and flash.HAS_TRITON):
            raise RuntimeError("Blackwell path requires Triton")
        if valid is None:
            valid = x != BOS
        docs, rel, a, b = document_layout(x, c.vocab)
        # Training uses fixed-shape FlexAttention; long CUDA eval avoids O(T^2) dense masks.
        use_flex = x.is_cuda and (self.training or x.size(1) >= 128)
        layout = attention_layout(docs, use_flex, training=self.training)
        rope = tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())
        embedding = self.emb(x)
        delta = 0.05*embedding.roll(c.d//2, -1)
        streams = torch.stack((embedding + delta, embedding - delta), -2)
        mem = self.memory(a, b, x)
        anchor_bank = value0 = None
        anchors, routes, semantic, gates, queries, sig_queries = [], [], [], [], [], []
        collect_sem = (self.training and not self.mtp_only
                       and c.sigreg in ("sem", "both", "e2", "e2_depth"))
        fast_stream = c.blackwell_triton and x.is_cuda and ops.HAS_TRITON
        compile_stream = fast_stream and self.training
        for i, block in enumerate(self.layers):
            if compile_stream:
                before = h = _compiled_ops()[8](streams)
            else:
                x0, x1 = streams.unbind(-2)
                before = h = 0.6*x0 + 0.4*x1
            if i % c.depth_stride == 0:
                anchors.append(_compiled_ops()[11](h) if compile_stream else F.rms_norm(h.float(), (c.d,), eps=EPS))
                if not fast_stream:
                    anchor_bank = torch.stack(anchors, -2)
            value_logits = None
            if i:
                route = self.depth[str(i)]
                h = route.forward_anchors(h, anchors) if fast_stream else route(h, anchor_bank)
                value_logits = route.value_logits
            if i in c.static_layers:
                h = self.memory.inject(h, mem, c.static_layers.index(i))
            if i in c.readers:
                h, counts, gate, q, sq = self.semantic[str(i)](h, self.bank, valid, collect_sem)
                semantic.append(counts)
                gates.append(gate)
                if diagnostics:
                    queries.append(q)
                if collect_sem:
                    sig_queries.append(sq)
            if h is not before:
                streams = _compiled_ops()[9](streams, h, before) if compile_stream else streams + (h-before).unsqueeze(-2)
            args = streams, rope, layout, rel, valid, value0, value_logits
            if (c.checkpoint_blocks and torch.is_grad_enabled() and not self.mtp_only
                    and self.emb.weight.requires_grad):
                streams, value0, counts = checkpoint(block, *args, use_reentrant=False,
                                                    preserve_rng_state=False)
            else:
                streams, value0, counts = block(*args)
            if counts is not None:
                routes.append(counts)
        if fast_stream and (taps or c.sigreg in ("depth", "both", "e2_depth")):
            anchor_bank = torch.stack(anchors, -2)
        if compile_stream:
            h = _compiled_ops()[13](
                streams, anchors[1], anchors[2], anchors[3],
                self.backout_beta, self.backout_lam, self.final.weight,
            )
        else:
            x0, x1 = streams.unbind(-2)
            h = self.backout_beta*x0 + (1-self.backout_beta)*x1
            rho = (h.square().mean(-1, keepdim=True) + EPS).sqrt()
            if fast_stream:
                h = self.final(h - rho*(self.backout_lam[0]*anchors[1]
                                        + self.backout_lam[1]*anchors[2]
                                        + self.backout_lam[2]*anchors[3]))
            else:
                h = self.final(h - rho*(self.backout_lam[:, None]*anchor_bank[..., 1:4, :]).sum(-2))
        valid_f = valid.float()
        info = dict(rel=rel, docs=docs, prev2=a, prev=b, moe_counts=torch.stack(routes),
                    sem_counts=torch.stack(semantic), gates=torch.stack([g.mean() for g in gates]),
                    sem_gate_sums=torch.stack([(g.squeeze(-1).float()*valid_f).sum() for g in gates]))
        if diagnostics:
            info["geometry"] = geometry(queries, gates, anchors, x,
                                        max(1, x.numel()//1024) if self.training else 1)
        if taps:
            info["taps"] = anchor_bank.detach()
        if self.mtp is not None:
            info["draft_hidden"] = self.mtp(h, embedding, rel, rope, layout)
        reg = h.new_zeros(())
        if self.training and not self.mtp_only and self.sigreg is not None:
            mask = (valid & x.ne(BOS)).flatten()
            if c.sigreg in ("e2", "e2_depth"):
                q = torch.cat(sig_queries, 0)*math.sqrt(c.sem_key)
                term, _ = self.sigreg.ada_forward(q, mask, self.e2_group_weights())
                reg = reg + term*self.e2_lambda
            elif collect_sem:
                q = torch.cat(sig_queries, 0)*math.sqrt(c.sem_key)
                term, _ = self.sigreg(q, mask, slices=64, floor=0.015)
                reg = reg + (0.010*term)*self.sigreg_scale
            if c.sigreg in ("depth", "both", "e2_depth"):
                depth = anchor_bank[..., 1:, :].flatten(0, 1).transpose(0, 1)
                term, _ = self.sigreg(depth, mask, slices=128, floor=0.010)
                reg = reg + (0.025*term)*self.sigreg_scale
        info["sigreg"] = reg
        return h, info

    def forward(self, x, y, *, diagnostics=False):
        if y.shape != x.shape:
            raise ValueError("Labels and inputs must align")
        y = y.masked_fill(y == BOS, IGNORE)
        valid = y >= 0
        h, info = self.features(x, valid, diagnostics=diagnostics)
        z = self.c.z_loss if self.training else 0.
        if self.mtp_only and self.training:
            main = h.new_zeros(())
            info["mix"] = info["base"] = torch.zeros_like(y, dtype=h.dtype)
        else:
            ptr = self.pointer(h, x, info["prev2"], info["prev"], info["docs"], y)
            ce = self.ce(h, self.emb.weight, y, ptr, z_loss=z, anchor_weight=self.anchor_buf)
            main = ce["loss"] + info["sigreg"]
            info.update(mix=ce["mix"], base=ce["base"], pointer=ptr, z_loss=ce["z_loss"])
        draft = main.new_zeros(())
        if self.mtp is not None:
            targets = y.masked_fill(info["rel"] < 1, IGNORE)
            draft_ce = self.ce(info["draft_hidden"], self.emb.weight, targets, z_loss=z)
            draft = draft_ce["loss"]
            info["draft_nll"] = draft_ce["mix"]
        info.update(main=main, draft=draft)
        return (draft if self.mtp_only else main + self.c.mtp_weight*draft), info

    @torch.no_grad()
    def commit_usage(self, moe_counts, sem_counts, *, rate=0.025):
        if not self.training or self.mtp_only:
            return
        for i, count in zip(self.c.sites, moe_counts, strict=True):
            expert = self.layers[i].experts
            commit_load(count, expert.bias, expert.ema, rate=rate)
        pooled = sem_counts.mean(0)
        gentle = bool(self.c.v30_dynamics)
        for reader, local in zip(self.semantic.values(), sem_counts, strict=True):
            first, second = 0.75*local + 0.25*pooled
            commit_load(first, reader.b1, reader.ema1, rate=rate, gentle_floor=gentle)
            commit_load(second, reader.b2, reader.ema2, rate=rate, gentle_floor=gentle)

    def census(self):
        # Count actual tensor storage, subtract the unselected whole experts only.
        stored = sum(p.numel() for p in self.parameters())
        inactive = 0
        for block in self.layers:
            if block.experts is not None:
                for bank in (block.experts.up, block.experts.down):
                    inactive += bank[self.c.top_k:].numel()
        expected = self.c.expected_counts()
        if stored != expected["stored"] or inactive != expected["inactive"]:
            raise AssertionError(f"Shape algebra disagrees with module census {(stored, inactive)}")
        return dict(stored=stored, active=stored-inactive, inactive=inactive,
                    tensors=len(list(self.parameters())), by_group=expected["by_group"])

    def export_metadata(self, tokenizer_sha256=None):
        c = self.c
        shape = asdict(c)
        for key in ("blackwell_triton", "sigreg", "checkpoint_blocks", "chunk_tokens", "v30_dynamics"):
            shape.pop(key)
        return {
            "format": "KORA2", "version": 2, "architecture": "kora-v2.7plus-relu2",
            "config": shape, "counts": self.census(), "tokenizer_sha256": tokenizer_sha256,
            "special_ids": dict(zip(SPECIAL, range(len(SPECIAL)))), "missing_history": c.vocab,
            "tied_output": "emb.weight", "rms_eps": EPS,
            "required": ["mhc2", "canon4", "gated_gqa", "depth_route", "depth_backout",
                         "skip_hash_n2", "latin_xor", "dual_copy_witness", "confidence_guard"],
            "layers": [dict(index=i, attention="global", ffn="relu2", routed=i in c.sites,
                            width=c.shared if i in c.sites else c.ff) for i in range(c.layers)],
            "rope": dict(pairing="split_half", pairs=c.head//4, grid_width=c.head,
                         theta=c.theta, positions="document_relative"),
            "mhc2": dict(seed_roll=c.d//2, seed_gain=0.05, read=[0.6, 0.4],
                         priors=[3., 0., 0.2, -0.2], write_gain=2.),
            "canon_lags": [0, 1, 2, 3], "route_anchor_ids": c.anchors,
            "tap_ids": c.anchors, "tap_stage": "pre_route_rms0", "backout_ids": c.anchors[1:4],
            "experts": dict(sites=c.sites, shape="expert,out,in", tie="first_max",
                            routing="logits_plus_bias", weights="raw_softmax", gain=2),
            "engram": dict(hashes=HASHES, types=["bi"]*3+["skip2"]+["tri"]*3+["skip2"],
                           table_rows=[4*c.bi, 4*c.tri], slice_width=c.mem//4),
            "semantic": dict(shortlist=8, top=4, side=c.sem_side, value_dim=c.sem_value,
                             xor_width=16, tau_bounds=[2, 32], selector="additive_then_xor"),
            "pointer": dict(heads=2, width=32, guard="log_pmax_clamp_-12_0",
                            key_lag=1, witness=True),
            "mtp": dict(proposals=int(c.enable_mtp), tied_output="emb.weight",
                        family="causal_joint", previous_hidden_lag=1),
            "kv_bf16": c.kv_bytes(), "quantization": ["BF16", "Q8", "Q4_0"],
            "expert_quantization": "independent_output_rows_per_expert",
            "weight_layout": dict(linear="out,in", embedding="token,channel",
                                  kv="K_then_V", norm_gain="affine", expert="expert,out,in"),
            "block_order": ["depth_route", "static", "semantic", "attention", "feed_forward"],
            "output_gate": "sigmoid_per_query_head",
            "confidence": dict(detached=True, feature="(clamp(log_pmax,-12,0)+3)/3"),
            "backout": "beta_blend_minus_rms_scaled_taps",
            "semantic_routing": "bias_for_selection_only",
            "quantization_hints": dict(Q8="row_int8_fp32_scale", Q4_0="row_blocks_32_fp16_scale"),
        }

    def export_weights(self):
        """Stable dotted names. Drop optimizer-only load EMAs, keep all selection biases."""
        return {name: tensor.detach() for name, tensor in self.state_dict().items()
                if not name.endswith((".ema", ".ema1", ".ema2"))}

