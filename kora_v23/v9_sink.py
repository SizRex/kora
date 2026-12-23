"""Learned zero-value attention sinks and an independent FP64 gradient oracle."""

from __future__ import annotations

import inspect
import math
from functools import lru_cache

import torch


def lse_adapter(fn, aux_request=None):
    """Choose one public Flex API before graph capture. Never guess inside a graph."""
    parameters = inspect.signature(fn).parameters
    if "return_aux" in parameters and aux_request is not None:
        request = aux_request(lse=True)

        def modern(q, k, v, block_mask):
            a, aux = fn(q, k, v, block_mask=block_mask, enable_gqa=True, return_aux=request)
            return a, aux.lse

        return "return_aux", modern
    if "return_lse" in parameters:

        def legacy(q, k, v, block_mask):
            return fn(q, k, v, block_mask=block_mask, enable_gqa=True, return_lse=True)

        return "return_lse", legacy
    raise RuntimeError("C1 requires differentiable public FlexAttention LSE")


@lru_cache(maxsize=1)
def flex_lse_api():
    from torch.nn.attention import flex_attention as flex

    return lse_adapter(flex.flex_attention, getattr(flex, "AuxRequest", None))


def attenuate(a, lse, sink):
    # Both public APIs supply natural logarithms. Never detach LSE.
    # A two-way softmax is sigmoid(LSE - sink) but its sink derivative
    # uses the small probability directly, avoiding 1 - rounded_alpha.
    # This binary reduction adds no attention column, matmul or KV state.
    logits = torch.stack((lse.float(), sink.float()[None, :, None].expand_as(lse)), dim=-1)
    alpha = logits.softmax(-1)[..., 0]
    return (a.float() * alpha[..., None]).to(a.dtype)


def dense_sink(q, k, v, sink, mask):
    """Factorized fallback for math attention and rectangular cache reads.

    Keeping the original QK and AV sizes makes the matrix count invariant.
    Cache masks already include the absolute offset of each suffix query.
    """
    with torch.autocast(q.device.type, enabled=False):
        dtype = (
            torch.float64
            if q.device.type == "cpu"
            and q.dtype == torch.float32
            and q.size(0) == 1
            and not torch.is_grad_enabled()
            else torch.float32
        )
        groups = q.size(1) // k.size(1)
        key = k.to(dtype).repeat_interleave(groups, dim=1)
        value = v.to(dtype).repeat_interleave(groups, dim=1)
        scores = (q.to(dtype) @ key.mT) * (q.size(-1) ** -0.5)
        if mask is None:
            cols = torch.arange(k.size(-2), device=q.device)
            mask = (cols[:, None] >= cols[None, :])[None]
        legal = mask[:, None]
        safe = scores.masked_fill(~legal, torch.finfo(dtype).min)
        lse = safe.logsumexp(-1)
        a = (safe.softmax(-1) * legal) @ value
        return attenuate(a, lse, sink).to(q.dtype)


def explicit_oracle(q, k, v, sink, legal):
    """Append one real logit and a zero-valued slot, with independent GQA expansion."""
    index = torch.arange(q.size(1), device=q.device) // (q.size(1) // k.size(1))
    keys, values = (x.double().index_select(1, index) for x in (k, v))
    scores = (q.double() @ keys.mT) / math.sqrt(q.size(-1))
    scores = scores.masked_fill(~legal[:, None], -torch.inf)
    extra = sink.double()[None, :, None, None].expand(*scores.shape[:-1], 1)
    weights = torch.cat((scores, extra), -1).softmax(-1)
    padded = torch.cat((values, torch.zeros_like(values[..., :1, :])), -2)
    return weights @ padded, scores.logsumexp(-1)


def errors(actual, expected):
    result = {}
    for key, got, ref in zip(("Y", "LSE", "dQ", "dK", "dV", "dSink"), actual, expected, strict=True):
        if got.shape != ref.shape or not torch.isfinite(got).all() or not torch.isfinite(ref).all():
            raise ArithmeticError(f"invalid C1 tensor {key}")
        diff = got.detach().double() - ref.detach().double()
        result[key] = {
            "max_abs": float(diff.abs().max()),
            "relative_l2": float(diff.norm() / ref.detach().double().norm().clamp_min(1e-20)),
        }
    if not actual[-1].abs().sum().item():
        raise ArithmeticError("zero sink gradient")
    return result


def sink_preflight(device, *, backend, lengths, dtype, check_negative=False):
    """Exercise the actual packed GQA implementation and all four gradients.

    Inputs include a combined K/V producer, changing document masks at a fixed
    shape, a ragged tile and a single document. Do not disturb the training RNG.
    """
    from v9_core import document_mask, flex_builder

    pack = flex_builder(backend=backend, with_sink=True)
    generator = torch.Generator(device=device).manual_seed(4966)
    api, _ = flex_lse_api()
    summary = dict(api=api, dtype=str(dtype), backend=backend, cases=[])
    is_bf16 = dtype == torch.bfloat16
    if device.type == "cuda" and (not is_bf16 or backend != "inductor" or 1024 not in lengths):
        raise ValueError("the CUDA preflight must include native BF16 at full context")

    def via_flex(q, k, v, sink, packed):
        a, lse = packed.with_lse(q, k, v)
        return attenuate(a, lse, sink), lse

    run = torch.compile(via_flex, backend=backend, fullgraph=True, dynamic=False)
    for t in lengths:

        def normal(*shape):
            return torch.randn(*shape, generator=generator, device=device).to(dtype)

        q = normal(2, t, 8, 64).transpose(1, 2)
        k, v = (z.transpose(1, 2) for z in normal(2, t, 2, 4, 64).unbind(2))
        sink = torch.linspace(-1.0, 4.0, 8, device=device)
        inputs = tuple(z.detach().requires_grad_() for z in (q, k, v, sink))
        upstream = normal(2, 8, t, 64)
        pos = torch.arange(t, dtype=torch.int32, device=device)[None].expand(2, -1)
        rows = torch.arange(2, dtype=torch.int32, device=device)[:, None]
        cases = {
            "cuts": (pos >= t - 3).int() + (pos >= t - 1).int() + ((pos >= 8) & (rows == 1)).int(),
            "stripes": (pos + 2 * rows) // 35,
            "single": torch.zeros_like(pos),
        }
        for layout, docs in cases.items():
            mask = document_mask(docs)
            packed = pack(docs)
            with torch.enable_grad():
                exact = tuple(z.detach().double().requires_grad_() for z in inputs)
                out, lse = explicit_oracle(*exact, mask)
                ref = (out, lse, *torch.autograd.grad(out, exact, upstream.double()))
                value, logz = run(*inputs, packed)
                result = (value, logz, *torch.autograd.grad(value, inputs, upstream))
                metrics = errors(result, ref)
                if any(
                    m["relative_l2"] > (0.02 if is_bf16 else 1e-5)
                    or (not is_bf16 and m["max_abs"] > 1e-5)
                    for m in metrics.values()
                ):
                    raise ArithmeticError(f"C1 gradient preflight failed at T={t}, {layout}: {metrics}")
                case = dict(context=t, layout=layout, errors=metrics)
                if check_negative:
                    a, z = packed.with_lse(*inputs[:3])
                    broken = attenuate(a, z.detach(), inputs[-1])
                    wrong = torch.autograd.grad(broken, inputs, upstream)
                    negative = errors((broken, z, *wrong), ref)
                    gap = max(negative[k]["relative_l2"] for k in ("dQ", "dK"))
                    if gap < 0.025:
                        raise ArithmeticError("detached LSE did not expose a Q/K gradient error")
                    case["detached_lse_qk_relative_l2"] = gap
                summary["cases"].append(case)
            del ref, out, result, value, logz, packed, exact
    return summary
