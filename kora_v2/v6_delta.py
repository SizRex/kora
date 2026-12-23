"""Causal document memory. States use [batch, head, value, key] in FP32."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

HEADS, DIM, CHUNK = 4, 32, 64
FF_COMPENSATION = HEADS * (4 * DIM + 4) // 3


def delta_step(state, q, k, v, z, alpha, eta, gate, reset, signed):
    """Literal reference rule, also used to save the first verifier state."""
    prior = state * alpha[..., None, None].masked_fill(reset[:, None, None, None], 0.)
    keep = z if signed else z.abs()
    old = (prior @ k.unsqueeze(-1)).squeeze(-1)
    update = (keep - 1.)[..., None] * old + ((1. - z.abs()) * eta)[..., None] * v
    state = prior + update.unsqueeze(-1) * k.unsqueeze(-2)
    return gate[..., None] * (state @ q.unsqueeze(-1)).squeeze(-1), state


def delta_serial(q, k, v, z, alpha, eta, gate, bos, initial, signed=True):
    """Oracle for tests. The training path never executes a token loop."""
    out, state = [], initial
    for i in range(q.shape[1]):
        row, state = delta_step(state, q[:, i], k[:, i], v[:, i], z[:, i], alpha[:, i],
                                eta[:, i], gate[:, i], bos[:, i], signed)
        out.append(row)
    return torch.stack(out, 1), state


def delta_wy(q, k, v, z, alpha, eta, gate, bos, initial, signed=True, chunk_size=CHUNK):
    """Chunked gated WY scan in pure PyTorch. q,k,v [B,T,H,D], controls [B,T,H].

    For a chunk with incoming X=S_in.T, let U be its rank-one update vectors.
      (I+tril(beta * R * K K.T,-1)) U = write - beta * enter * K X
    Solve both RHS together to obtain U = Y - W X. Local outputs and
    chunk transfers are affine maps of X. Only the small carry crosses chunks.
    """
    b, t, h, d = q.shape
    if t == 1:
        row, s = delta_step(initial, q[:, 0], k[:, 0], v[:, 0], z[:, 0], alpha[:, 0],
                            eta[:, 0], gate[:, 0], bos[:, 0], signed)
        return row[:, None], s
    width = min(chunk_size, t)
    n = (t + width - 1) // width
    extra = n * width - t

    def tiles(x, fill=0.):
        x = x.transpose(1, 2).contiguous()
        if extra:
            x = F.pad(x, (0, 0, 0, extra), value=fill)
        return x.reshape(b * h, n, width, -1)

    q, k, v = tiles(q), tiles(k), tiles(v)
    z = tiles(z[..., None], 1.)
    alpha = tiles(alpha[..., None], 1.)
    eta, gate = tiles(eta[..., None]), tiles(gate[..., None])
    reset = tiles(bos[:, :, None, None].expand(-1, -1, h, -1))
    # A cut erases the prior before the current write. Build interval products
    # by doubling suffix lengths (six stages for 64). There is no division by
    # a prefix, logarithm of zero, or rounded cancellation across documents.
    # Unlike a zero-as-BOS shortcut, this also differentiates correctly at alpha=0.
    products = alpha.masked_fill(reset, 0.)
    stride = 1
    while stride < width:
        earlier = F.pad(products[..., :-stride, :], (0, 0, stride, 0), value=1.)
        products = torch.cat((products, products[..., -1:] * earlier), -1)
        stride *= 2
    enter = products[..., -1:]
    idx = torch.arange(width, device=q.device)
    lag = idx[:, None] - idx[None, :]
    lengths = F.pad(products[..., :width-1], (1, 0), value=1.)
    decay = lengths.gather(-1, lag.clamp_min(0).expand(b*h, n, -1, -1)).tril()
    beta = 1. - (z if signed else z.abs())
    write = ((1. - z.abs()) * eta) * v
    system = ((k @ k.mT) * decay * beta).tril(-1)
    rhs = torch.cat((write, (beta * enter) * k), -1)
    yw = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
    # X_next = bias + transfer @ X. All solves and projections are batched.
    end_keys = k * decay[..., -1, :, None]
    bias, neg = (end_keys.mT @ yw).split(d, -1)
    transfer = enter[..., -1:, :] * torch.eye(d, device=q.device, dtype=q.dtype) - neg
    carry = initial.mT.reshape(b * h, d, d)
    incoming = []
    for i in range(n):
        incoming.append(carry)
        carry = torch.baddbmm(bias[:, i], transfer[:, i], carry)
    reads = (q @ k.mT) * decay
    local, correction = (reads @ yw).split(d, -1)
    out = gate * (local + (q * enter - correction) @ torch.stack(incoming, 1))
    out = out.reshape(b, h, n * width, d)[:, :, :t].transpose(1, 2)
    return out, carry.reshape(b, h, d, d).mT.contiguous()


class SignedDeltaMemory(nn.Module):
    """Identical projections for both controls. No learned biases or extra norm."""
    def __init__(self, d, signed=True):
        super().__init__()
        self.signed = signed
        self.qkv = nn.Linear(d, 3 * HEADS * DIM, bias=False)
        self.control = nn.Linear(d, 4 * HEADS, bias=False)
        self.out = nn.Linear(HEADS * DIM, d, bias=False)
        # Fixed priors span short and long time scales, shared by V2 and V3.
        self.register_buffer("prior", torch.tensor([[0., 0., 1., 3.],
                                                   [2., 4., 6., 9.],
                                                   [0., 0., 0., 0.],
                                                   [-1., -1., -1., -1.]]), persistent=False)
        nn.init.normal_(self.out.weight, std=.02)

    def inputs(self, x):
        with torch.autocast(x.device.type, enabled=False):
            u = F.rms_norm(x.float(), (x.size(-1),), eps=1e-5)
            q, k, v = self.qkv(u).unflatten(-1, (3, HEADS, DIM)).unbind(-3)
            z, a, eta, g = (self.control(u).unflatten(-1, (4, HEADS)) + self.prior).unbind(-2)
            return (F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, z.tanh(),
                    a.sigmoid(), eta.sigmoid(), g.sigmoid())

    def forward(self, x, bos, state=None, *, save_first=False):
        with torch.autocast(x.device.type, enabled=False):
            parts = self.inputs(x)
            if state is None:
                state = x.new_zeros((x.size(0), HEADS, DIM, DIM), dtype=torch.float32)
            if state.dtype != torch.float32 or state.shape != (x.size(0), HEADS, DIM, DIM):
                raise ValueError("invalid recurrent state")
            y, end = delta_wy(*parts, bos, state, self.signed)
            first = None
            if save_first:
                _, first = delta_step(state, *(p[:, 0] for p in parts), bos[:, 0], self.signed)
            z, a = parts[3:5]
            stats = torch.stack(((z < 0).float().mean((0, 1)), z.abs().mean((0, 1)),
                                 a.mean((0, 1)))).detach()
        return x + self.out(y.flatten(-2)), end, first, stats

