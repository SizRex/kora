"""E2 online residual from D4. One document-local [batch, head, key, value] matrix.

The reader sees alpha*S[t-1] before the current write. BOS erases the entire
carry and cannot write. There are no temporal attention keys or stored tokens.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from v11_core import BOS, stable_cpu

CHUNK = 64
MAX_ALPHA = 0.995
MAX_BETA = 0.90


def delta_step(state, k, v, alpha, beta, reset):
    """Literal pre-write read. A reset also erases the current key/value pair."""
    key = k.masked_fill(reset[:, None, None], 0.0)
    prior = state * alpha[None, :, None, None]
    prior = prior.masked_fill(reset[:, None, None, None], 0.0)
    read = (key.unsqueeze(-2) @ prior).squeeze(-2)
    write = beta[None, :, None] * (v - read)
    return read, prior + key.unsqueeze(-1) * write.unsqueeze(-2)


def delta_serial(k, v, alpha, beta, bos, initial, *, rounded=False):
    """Independent step-by-step reference and canonical BF16 per-write semantics."""
    state = initial
    out = []
    for i in range(k.size(1)):
        read, state = delta_step(state, k[:, i], v[:, i], alpha, beta, bos[:, i])
        if rounded:
            state = state.bfloat16().to(k.dtype)
        out.append(read)
    return torch.stack(out, 1), state


def delta_wy(k, v, alpha, beta, bos, initial, *, chunk_size=CHUNK):
    """Batched triangular WY solve with a small affine recurrence across tiles.

    With e_i the surviving incoming decay and D_ij the interval decay,
      (I + beta*tril(D * K K^T, -1)) [Y W] = beta [V, e K]
      U = Y - W S_in
      S_out = (D_last K)^T Y + (e_last I - (D_last K)^T W) S_in
      Read = e K S_in + tril(D * K K^T,-1) U
    A hard segmented mask, never prefix division/subtraction, cuts all edges
    through a BOS. The solution uses no loop over tokens or documents.
    """
    b, t, h, d = k.shape
    dv = v.size(-1)
    if t == 1:
        row, state = delta_step(initial, k[:, 0], v[:, 0], alpha, beta, bos[:, 0])
        return row[:, None], state
    width = min(t, chunk_size)
    n = (t + width - 1) // width
    extra = n * width - t

    def tiles(x):
        x = x.transpose(1, 2).contiguous()
        if extra:
            x = F.pad(x, (0, 0, 0, extra))
        return x.reshape(b, h, n, width, -1)

    key = tiles(k.masked_fill(bos[..., None, None], 0.0))
    value = tiles(v)
    cuts = F.pad(bos, (0, extra)).reshape(b, 1, n, width, 1).cumsum(-2)
    same = cuts == cuts.mT
    # Decay depends only on head and lag. Reuse this small grid across tiles.
    idx = torch.arange(width, device=k.device)
    lag = (idx[:, None] - idx[None, :]).clamp_min(0)
    a = alpha[None, :, None, None, None]
    decay = a.pow(lag) * same
    enter = a.pow((idx + 1)[:, None]) * (cuts == 0)
    # Right padding does not age the final carry.
    if extra:
        last = torch.arange(n, device=k.device) == n - 1
        end_decay = torch.where(last[:, None], decay[..., width - extra - 1, :], decay[..., -1, :])
        end_enter = torch.where(last[:, None, None], enter[..., width - extra - 1:width - extra, :],
                                enter[..., -1:, :])
    else:
        end_decay = decay[..., -1, :]
        end_enter = enter[..., -1:, :]
    end_key = key * end_decay.unsqueeze(-1)
    reads = ((key @ key.mT) * decay).tril(-1)
    beta = beta[None, :, None, None, None]
    rhs = beta * torch.cat((value, enter * key), -1)
    yw = torch.linalg.solve_triangular(beta * reads, rhs, upper=False, unitriangular=True)
    bias, neg = (end_key.mT @ yw).split((dv, d), -1)
    transfer = end_enter * torch.eye(d, device=k.device, dtype=k.dtype) - neg
    carry = initial.reshape(b * h, d, dv)
    matrices = transfer.reshape(b * h, n, d, d)
    bias = bias.reshape(b * h, n, d, dv)
    incoming = []
    for i in range(n):
        incoming.append(carry)
        carry = torch.baddbmm(bias[:, i], matrices[:, i], carry)
    prefix = torch.stack(incoming, 1).view(b, h, n, d, dv)
    local, correction = (reads @ yw).split((dv, d), -1)
    out = local + (enter * key - correction) @ prefix
    out = out.reshape(b, h, n * width, dv)[:, :, :t].transpose(1, 2)
    return out, carry.view(b, h, d, dv)


class FastWeight(nn.Module):
    """Reuse the first normalized semantic query and the reader's output projection.

    Values are a bounded view of the normalized, contextual reader input.
    All three controls have nonzero derivatives at initialization. The residual
    vanishes exactly at gate=0, without changing or copying the base parameters.
    """
    def __init__(self, c):
        super().__init__()
        h = c.sem_heads
        self.shape = (h, c.sem_key, c.sem_value)
        if c.d < h * c.sem_value:
            raise ValueError("the fast reader requires one value slice per head")
        self.decay = nn.Parameter(torch.linspace(1.0, 4.0, h))
        self.write = nn.Parameter(torch.zeros(h))
        self.gate = nn.Parameter(torch.full((h,), 0.04))

    def controls(self):
        # Even saturated logits cannot remove the decay or amplify the update.
        alpha = 0.75 + (MAX_ALPHA - 0.75) * self.decay.sigmoid()
        beta = 0.10 + (MAX_BETA - 0.10) * self.write.sigmoid()
        return alpha, beta, 0.5 * self.gate.tanh()

    def inputs(self, z, query):
        h, dk, dv = self.shape
        key = query.transpose(0, 1).reshape(*z.shape[:2], h, dk)
        value = z[..., :h * dv].unflatten(-1, (h, dv)).tanh()
        return key, value

    def forward(self, z, query, ids, cache=None):
        with torch.autocast(z.device.type, enabled=False):
            k, v = self.inputs(z.float(), query.float())
            alpha, beta, gate = self.controls()
            bos = ids == BOS
            initial = (k.new_zeros((len(k), *self.shape)) if cache is None else cache.fast.float())
            rounded = not self.training and getattr(self, "_rounded_kv", False)
            if rounded:
                # A BF16 write between every two tokens is nonlinear. Respect it
                # identically during prefill and decode, with no FP32 shadow.
                out, end = delta_serial(k, v, alpha, beta, bos, initial, rounded=True)
            elif stable_cpu(self, z) and not torch.compiler.is_compiling():
                # Match the harness's stable CPU inference reductions.
                out, end = delta_wy(k.double(), v.double(), alpha.double(), beta.double(), bos, initial.double())
                out, end = out.float(), end.float()
            else:
                out, end = delta_wy(k, v, alpha, beta, bos, initial)
            if cache is not None:
                first = None
                if cache.pending is not None and k.size(1) > 1:
                    _, first = delta_step(initial, k[:, 0], v[:, 0], alpha, beta, bos[:, 0])
                cache.save_fast(end, first)
            return (out * gate[None, None, :, None]).flatten(-2)
