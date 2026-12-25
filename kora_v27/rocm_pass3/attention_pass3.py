"""Variable-length causal GQA with one row owner per gradient. No mask tensor."""

import torch

from rocm_kernels_pass3 import check, launch


def spans(ids):
    n = ids.numel()
    check(ids.ndim == 2 and ids.size(1) % 64 == 0 and 64 <= n <= 12288, "GQA spans")
    marks = ids == 16384
    marks[:, 0] = True
    marks = marks.flatten()
    pos = torch.arange(n, dtype=torch.int32, device=ids.device)
    starts = torch.where(marks, pos, 0).cummax(0).values
    end = torch.where(marks.roll(-1), pos + 1, n).flip(0).cummin(0).values.flip(0)
    return torch.stack((starts, end), -1)


class Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, span, gate=None):
        n = len(q)
        check(
            0 < n <= 12288
            and n % 64 == 0
            and q.shape == (n, 8, 64)
            and k.shape == v.shape == (n, 4, 64)
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and span.shape == (n, 2)
            and span.dtype == torch.int32
            and span.is_contiguous()
            and span.device == q.device
            and span.data_ptr() % 8 == 0
            and all(z.device == q.device and z.is_contiguous() and z.data_ptr() % 32 == 0 for z in (q, k, v)),
            "GQA ABI",
        )
        out = torch.empty_like(q)
        lse = q.new_empty((n, 8), dtype=torch.float32)
        if gate is not None:
            check(
                gate.dtype == torch.bfloat16
                and gate.shape == (n, 8)
                and gate.is_contiguous()
                and gate.device == q.device,
                "GQA gate ABI",
            )
        gated = torch.empty_like(q) if gate is not None else out
        launch(
            "gqa_forward",
            (n // 32, 4, 1),
            out,
            lse,
            q,
            k,
            v,
            span,
            gated,
            gate if gate is not None else q,
            int(gate is not None),
        )
        ctx.save_for_backward(q, k, v, span, out, lse, gate)
        return gated

    @staticmethod
    def backward(ctx, grad):
        q, k, v, span, out, lse, gate = ctx.saved_tensors
        n = len(q)
        dy = grad.contiguous()
        if dy.data_ptr() % 32:
            dy = dy.clone()
        delta = torch.empty_like(lse)
        dq, dk, dv = map(torch.empty_like, (q, k, v))
        gated = gate is not None
        datt = torch.empty_like(q) if gated else dy
        dg = torch.empty_like(gate) if gated else None
        launch("gqa_delta", n, delta, out, dy, datt, dg if gated else dy, gate if gated else q, int(gated))
        dy = datt
        launch("gqa_dq", (n // 32, 4, 1), dq, q, k, v, dy, lse, delta, span)
        launch("gqa_dkv", (n // 64, 4, 1), dk, dv, q, k, v, dy, lse, delta, span)
        return (dq, dk, dv, None, dg) if len(ctx.needs_input_grad) == 5 else (dq, dk, dv, None)
