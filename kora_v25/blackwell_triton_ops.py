"""Isolated Kora training operators for Blackwell. No device discovery at import.

The optimizer keeps the V25 physical state layout. Only the polar iteration
uses padded coordinates. CUDA graph support is scoped to the caller, including
the ragged expert products in both directions. No patch survives context exit.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

import kora_blackwell_turbo as turbo
import v11_core
import v11_dispatch
import v11_frontier
import v11_optim
import v25_arms
import v25_optim

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = tl = None

HAS_TRITON = triton is not None


@dataclass(frozen=True)
class _Part:
    group: int
    start: int
    copies: int
    rows: int
    cols: int

    def view(self, t):
        if t.ndim == 3:
            return t
        return t.narrow(0, self.start, self.copies * self.rows).unflatten(0, (self.copies, self.rows))


def _plan(groups, limit=5):
    """Agglomerate by extra polar GEMM work. Keep the two FFN size bands."""
    batches = {}
    for i, g in enumerate(groups):
        if not g["params"]:
            continue
        p = g["params"][0]
        if p.ndim not in (2, 3) or any(t.shape != p.shape for t in g["params"]):
            raise ValueError("Muon groups must be homogeneous matrices or expert stacks")
        layout = (g.get("split") if g.get("normuon") else None) or (
            (p.size(0) if p.ndim == 3 else 1, *p.shape[-2:]),
        )
        offset = 0
        for copies, rows, cols in layout:
            if min(copies, rows, cols) <= 0 or cols != p.size(-1):
                raise ValueError("invalid Muon block")
            if p.ndim == 3 and (copies, rows, cols) != tuple(p.shape):
                raise ValueError("expert stacks cannot be split into heads")
            r, s = sorted((rows, cols))
            if s > 1024:
                s = (s + 127) // 128 * 128
            batches.setdefault((r, s), []).append(_Part(i, offset, copies, rows, cols))
            offset += copies * rows
        if offset * p.size(-1) != p.numel():
            raise ValueError("incomplete Muon decomposition")

    def count(shape):
        return sum(p.copies * len(groups[p.group]["params"]) for p in batches[shape])

    def cost(shape):
        r, s = shape
        return r * r * (2 * s + r)

    while len(batches) > limit:
        choices = []
        for a in batches:
            for b in batches:
                if a >= b:
                    continue
                merged = max(a[0], b[0]), max(a[1], b[1])
                extra = sum(count(t) * (cost(merged) - cost(t)) for t in (a, b))
                choices.append((extra, a, b, merged))
        _, a, b, merged = min(choices)
        parts = batches.pop(a) + batches.pop(b)
        batches.setdefault(merged, []).extend(parts)
    # Do not pad a homogeneous, already aligned production FFN just because
    # it shares the generic arena binning rule (1440 and 3168 in particular).
    result = {}
    for (r, s), parts in batches.items():
        widths = {max(p.rows, p.cols) for p in parts}
        if len(widths) == 1 and next(iter(widths)) % 32 == 0:
            s = next(iter(widths))
        result.setdefault((r, s), []).extend(parts)
    return dict(sorted(result.items()))


def _polar_batch(x, spans):
    """The five V11 quintics on already normalized [batch, short, long].

    Real arithmetic permits zero padding. Floating point GEMM reduction trees
    can still differ. The adaptive trace MUST divide by the true short side,
    especially for H2 semantic heads or V batched with the G1 expert stack.
    """
    dtype = x.dtype
    for i in range(5):
        a, b, c = v11_optim.FAST_QUINTIC
        gram = torch.bmm(x, x.mT)
        if i == 0:
            sq = torch.bmm(gram, gram)
            scale = 0.97 * sq.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12).pow(-0.25)
            s2 = scale.square()
            x = (x.float() * scale).to(dtype)
            correction = (gram.float() * (b * s2) + sq.float() * (c * s2.square())).to(dtype)
        elif i < 3:
            correction = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        else:
            diag = gram.diagonal(dim1=-2, dim2=-1).float()
            energy = torch.cat([diag[lo:hi, :short].mean(-1) for lo, hi, short in spans])
            expansion = ((0.80 - energy[:, None, None]) / 0.30).clamp(0.0, 1.0)
            a0, a1, a2 = (
                ref + (fast - ref) * expansion
                for fast, ref in zip(v11_optim.FAST_QUINTIC, v11_optim.REFINE_QUINTIC, strict=True)
            )
            sq = torch.bmm(gram, gram)
            correction = (gram.float() * a1 + sq.float() * a2).to(dtype)
            x = (x.float() * a0 + torch.bmm(correction, x).float()).to(dtype)
            continue
        x = torch.baddbmm(x, correction, x, beta=a)
    return x


def _bucket_step(shape, inputs):
    """Pack once per polar batch. Preserve all physical hyperparameters."""
    padded, spans, moments = [], [], []
    start = 0
    for weights, grads, bufs, emas, lr, mu, wd, cwd in inputs:
        g = torch.cat(grads, 0)
        if bufs:
            mom = torch.cat(bufs, 0).lerp(g, 1.0 - mu)
            u = g.lerp(mom, mu).float()
        else:
            # The CPU reference uses a distinct two-dimensional lerp epilogue.
            mom, u = None, g.float()
        moments.append(mom)
        u = (u / u.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)).to(
            torch.bfloat16 if u.is_cuda else torch.float32
        )
        if u.size(-2) > u.size(-1):
            u = u.mT
        r, s = u.shape[-2:]
        spans.append((start, start + len(u), r))
        start += len(u)
        padded.append(F.pad(u, (0, shape[1] - s, 0, shape[0] - r)) if (r, s) != shape else u)
    polar = _polar_batch(torch.cat(padded, 0), spans)
    results = []
    for i, (weights, grads, bufs, emas, lr, mu, wd, cwd) in enumerate(inputs):
        lo, hi, short = spans[i]
        rows, cols = weights[0].shape[-2:]
        u = polar[lo:hi, :short, :max(rows, cols)]
        u = (u.mT if rows > cols else u).float()
        ema = None
        if emas:
            ema = torch.cat(emas, 0)
            u = v11_optim.normalize_rows(u, ema)
        w = torch.cat(weights, 0).float()
        if cwd:
            w = w - (lr * wd) * v11_optim.cautious_source(w, u)
        else:
            w = w * (1.0 - lr * wd)
        results.append(((w - lr * u).to(weights[0].dtype), moments[i], ema))
    return results


def _cpu_lookahead(params, state, mu):
    """Match the CPU foreach partition before polar batching, including packed KV.

    The vectorized lerp epilogue depends on the number of elements per call.
    A one-ULP difference can change a later cautious decay sign decision.
    """
    bufs = [state[p]["momentum_buffer"] for p in params]
    grads = [p.grad for p in params]
    if params[0].ndim == 3:
        result = []
        for g, b in zip(grads, bufs, strict=True):
            gs, bs = g.unbind(), b.unbind()
            torch._foreach_lerp_(bs, gs, 1.0 - mu)
            result.append(torch.stack([a.lerp(t, mu) for a, t in zip(gs, bs, strict=True)]))
        return result
    torch._foreach_lerp_(bufs, grads, 1.0 - mu)
    return torch.stack(grads).lerp_(torch.stack(bufs), mu).unbind()


class ConsolidatedFastMuon(torch.optim.Optimizer):
    """Drop-in NorMuon. With missing gradients only active slices are packed."""

    def __init__(self, groups, *, compile_kernels=True):
        super().__init__(groups, dict(momentum=v11_optim.MUON_MOMENTUM, weight_decay=0.03))
        self.batches = _plan(self.param_groups)
        self._rates = {}
        self._run = _bucket_step
        if compile_kernels and any(t.is_cuda for g in self.param_groups for t in g["params"]):
            self._run = torch.compile(_bucket_step, fullgraph=True, dynamic=False)

    def batch_shapes(self):
        return [(sum(p.copies * len(self.param_groups[p.group]["params"]) for p in parts), *shape)
                for shape, parts in self.batches.items()]

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.batches = _plan(self.param_groups)
        self._rates.clear()

    @torch.no_grad()
    def step(self):
        live, cpu = {}, {}
        for i, g in enumerate(self.param_groups):
            ps = [p for p in g["params"] if p.grad is not None]
            if not ps:
                continue
            for p in ps:
                st = self.state[p]
                if not st:
                    st["momentum_buffer"] = torch.zeros_like(p)
                    if g.get("normuon"):
                        st["row_ema"] = p.new_zeros((*p.shape[:-1], 1), dtype=torch.float32)
                    st["step"] = 0
                st["step"] += 1
            if i not in self._rates or self._rates[i].device != ps[0].device:
                self._rates[i] = ps[0].new_empty((), dtype=torch.float32)
            self._rates[i].fill_(g["lr"])
            live[i] = ps
            if ps[0].device.type == "cpu":
                cpu[i] = _cpu_lookahead(ps, self.state, g["momentum"])

        for shape, parts in self.batches.items():
            inputs = []
            for part in parts:
                i = part.group
                if i not in live:
                    continue
                ps, g = live[i], self.param_groups[i]
                weights = tuple(part.view(p) for p in ps)
                if i in cpu:
                    grads, bufs = tuple(part.view(t) for t in cpu[i]), ()
                else:
                    grads = tuple(part.view(p.grad) for p in ps)
                    bufs = tuple(part.view(self.state[p]["momentum_buffer"]) for p in ps)
                emas = tuple(part.view(self.state[p]["row_ema"]) for p in ps) if g.get("normuon") else ()
                inputs.append((weights, grads, bufs, emas, self._rates[i], g["momentum"],
                               g["weight_decay"], bool(g.get("cwd"))))
            if not inputs:
                continue
            with torch.autocast(inputs[0][0][0].device.type, enabled=False):
                results = self._run(shape, tuple(inputs))
            dest, src = [], []
            for (weights, _, bufs, emas, *_), (w, m, e) in zip(inputs, results, strict=True):
                for targets, data in ((weights, w), (bufs, m), (emas, e)):
                    if targets:
                        dest.extend(targets)
                        src.extend(data.split(targets[0].size(0)))
            torch._foreach_copy_(dest, src)
            del results, src, dest


if HAS_TRITON:
    @triton.jit
    def _sink_columns(U, Part, M: tl.constexpr, N: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr):
        i = tl.program_id(0) * BM + tl.arange(0, BM)
        j = tl.program_id(1) * BN + tl.arange(0, BN)
        u = tl.load(U + i[:, None] * N + j[None, :],
                    (i[:, None] < M) & (j[None, :] < N), other=0.0).to(tl.float32)
        tl.store(Part + tl.program_id(0) * N + j, tl.sum(u * u, 0), j < N)

    @triton.jit
    def _sink_rows(U, Norm, Out, N: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr):
        # Fuse a column division with the following complete row reduction.
        j = tl.arange(0, BLOCK)
        offset = tl.program_id(0) * N + j
        u = tl.load(U + offset, j < N, other=0.0).to(tl.float32)
        norm = tl.load(Norm + j, j < N, other=1.0)
        v = u / (norm + EPS)
        tl.store(Out + offset, v / (tl.sqrt(tl.sum(v * v, 0)) + EPS), j < N)


def _sinkhorn_triton_step(w, g, mom, lr, beta, wd, clean, tau_g):
    m, n = w.shape
    gf = g.float()
    momentum = mom.lerp(gf, 1.0 - beta)
    z = torch.lerp(gf, momentum, beta)
    rho = torch.linalg.vector_norm(z, dim=1, keepdim=True)
    active = rho > v11_optim.BALANCE_TAU * rho.mean()
    if clean:
        gn = torch.linalg.vector_norm(gf, dim=1, keepdim=True)
        active = active & (gn > tau_g * gn.mean())
    eps = v11_optim.BALANCE_EPS
    u = (z.masked_fill(~active, 0.0) / (rho + eps)).contiguous()
    for _ in range(v11_optim.BALANCE_K // 2):
        part = u.new_empty((triton.cdiv(m, 256), n))
        _sink_columns[(part.size(0), triton.cdiv(n, 32))](u, part, m, n, 256, 32)
        norms = part.sum(0).sqrt()
        out = torch.empty_like(u)
        _sink_rows[(m,)](u, norms, out, n, triton.next_power_of_2(n), eps,
                         num_warps=1 if n <= 128 else 4)
        u = out
    direction = u * math.sqrt(n)
    wf = w.float()
    if wd:
        wf = wf - lr * wd * v11_optim.cautious_source(wf, direction)
    return (wf - lr * direction).to(w.dtype), momentum


class FastBalancedNesterov(turbo.FastBalancedNesterov):
    """Keep the original H1 gate, per-table gamma and checkpoint keys."""

    def __init__(self, groups, *, clean=False, compile_kernels=True, triton_sinkhorn=False):
        super().__init__(groups, clean=clean, compile_kernels=compile_kernels)
        cuda = all(p.is_cuda for g in self.param_groups for p in g["params"])
        self.compile_kernels = compile_kernels and cuda
        self.use_triton = triton_sinkhorn and HAS_TRITON and cuda and v11_optim.BALANCE_K % 2 == 1

    def _get_fn(self, shape):
        if not self.use_triton or shape[1] > 4096:
            return super()._get_fn(shape)
        if shape not in self._fns:
            self._fns[shape] = (torch.compile(_sinkhorn_triton_step, fullgraph=True, dynamic=False)
                                if self.compile_kernels else _sinkhorn_triton_step)
        return self._fns[shape]

    def _lr_tensor(self, gidx, val, device):
        if gidx not in self._lr_bufs or self._lr_bufs[gidx].device != device:
            self._lr_bufs[gidx] = torch.empty((), dtype=torch.float32, device=device)
        return self._lr_bufs[gidx].fill_(val)


def build_pass2_optimizer(model, dev=None, *, compile_kernels=True, triton_sinkhorn=False):
    """Use V25 ownership, schedules and checkpoint state verbatim."""
    dev = model.emb.weight.device if dev is None else torch.device(dev)
    opt = v25_optim.build_v25_optimizer(model, dev)
    compiled = compile_kernels and dev.type == "cuda"
    opt.muon = ConsolidatedFastMuon(opt.muon.param_groups, compile_kernels=compiled)
    if opt.sinkhorn is not None:
        opt.sinkhorn = FastBalancedNesterov(
            opt.sinkhorn.param_groups, clean=opt.clean_sinkhorn,
            compile_kernels=compiled, triton_sinkhorn=triton_sinkhorn,
        )
    opt.refresh()
    return opt


# Two-stream mHC. The RMS-normalized activation is recomputed in backward.
# Only the original stream storage, four scalars per token and the inverse
# RMS survive the read. The write saves references to its inputs.
if HAS_TRITON:
    @triton.jit
    def _hc_dot(W, j, mask, z0, z1, D: tl.constexpr, BF16: tl.constexpr):
        u = tl.load(W + j, mask, other=0.0).to(tl.float32)
        v = tl.load(W + D + j, mask, other=0.0).to(tl.float32)
        if BF16:
            u = u.to(tl.bfloat16).to(tl.float32)
            v = v.to(tl.bfloat16).to(tl.float32)
        s = tl.sum(z0 * u + z1 * v, 0)
        if BF16:
            s = s.to(tl.bfloat16).to(tl.float32)
        return s

    @triton.jit
    def _hc_read_fwd(X, W, Y, C, Inv, N: tl.constexpr, D: tl.constexpr,
                     BLOCK: tl.constexpr, BF16: tl.constexpr):
        i = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        mask = j < D
        off = i * (2 * D) + j
        x0 = tl.load(X + off, mask, other=0.0).to(tl.float32)
        x1 = tl.load(X + off + D, mask, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1, 0) / (2 * D) + 1.0e-5)
        z0, z1 = x0 * inv, x1 * inv
        if BF16:
            z0 = z0.to(tl.bfloat16).to(tl.float32)
            z1 = z1.to(tl.bfloat16).to(tl.float32)
        p = tl.sigmoid(_hc_dot(W, j, mask, z0, z1, D, BF16) + 3.0)
        a = tl.sigmoid(_hc_dot(W + 2 * D, j, mask, z0, z1, D, BF16))
        w0 = 2.0 * tl.sigmoid(_hc_dot(W + 4 * D, j, mask, z0, z1, D, BF16) + 0.2)
        w1 = 2.0 * tl.sigmoid(_hc_dot(W + 6 * D, j, mask, z0, z1, D, BF16) - 0.2)
        tl.store(Y + i * D + j, a * x0 + (1.0 - a) * x1, mask)
        tl.store(C + i, p)
        tl.store(C + N + i, a)
        tl.store(C + 2 * N + i, w0)
        tl.store(C + 3 * N + i, w1)
        tl.store(Inv + i, inv)

    @triton.jit
    def _hc_read_bwd(X, W, C, Inv, DY, DP, DW0, DW1, DX, DL, N: tl.constexpr,
                     D: tl.constexpr, BLOCK: tl.constexpr, BF16: tl.constexpr):
        i = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        mask = j < D
        off = i * (2 * D) + j
        x0 = tl.load(X + off, mask, other=0.0).to(tl.float32)
        x1 = tl.load(X + off + D, mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + i * D + j, mask, other=0.0).to(tl.float32)
        inv = tl.load(Inv + i)
        p = tl.load(C + i)
        a = tl.load(C + N + i)
        s0 = 0.5 * tl.load(C + 2 * N + i)
        s1 = 0.5 * tl.load(C + 3 * N + i)
        d0 = tl.load(DP + i) * p * (1.0 - p)
        d1 = tl.sum(dy * (x0 - x1), 0) * a * (1.0 - a)
        d2 = 2.0 * tl.load(DW0 + i) * s0 * (1.0 - s0)
        d3 = 2.0 * tl.load(DW1 + i) * s1 * (1.0 - s1)
        if BF16:
            d0 = d0.to(tl.bfloat16).to(tl.float32)
            d1 = d1.to(tl.bfloat16).to(tl.float32)
            d2 = d2.to(tl.bfloat16).to(tl.float32)
            d3 = d3.to(tl.bfloat16).to(tl.float32)
        tl.store(DL + i, d0)
        tl.store(DL + N + i, d1)
        tl.store(DL + 2 * N + i, d2)
        tl.store(DL + 3 * N + i, d3)
        dz0 = tl.full((BLOCK,), 0.0, tl.float32)
        dz1 = tl.full((BLOCK,), 0.0, tl.float32)
        for k in tl.static_range(4):
            u = tl.load(W + 2 * k * D + j, mask, other=0.0).to(tl.float32)
            v = tl.load(W + (2 * k + 1) * D + j, mask, other=0.0).to(tl.float32)
            if BF16:
                u = u.to(tl.bfloat16).to(tl.float32)
                v = v.to(tl.bfloat16).to(tl.float32)
            grad = (d0, d1, d2, d3)[k]
            dz0 += grad * u
            dz1 += grad * v
        if BF16:
            dz0 = dz0.to(tl.bfloat16).to(tl.float32)
            dz1 = dz1.to(tl.bfloat16).to(tl.float32)
        z0, z1 = x0 * inv, x1 * inv
        proj = tl.sum(z0 * dz0 + z1 * dz1, 0) / (2 * D)
        tl.store(DX + off, a * dy + inv * (dz0 - z0 * proj), mask)
        tl.store(DX + off + D, (1.0 - a) * dy + inv * (dz1 - z1 * proj), mask)

    @triton.jit
    def _hc_proj_grad(X, Inv, DL, Part, N: tl.constexpr, K: tl.constexpr,
                      BM: tl.constexpr, BK: tl.constexpr, BF16: tl.constexpr):
        i = tl.program_id(0) * BM + tl.arange(0, BM)
        j = tl.program_id(1) * BK + tl.arange(0, BK)
        x = tl.load(X + i[:, None] * K + j[None, :],
                    (i[:, None] < N) & (j[None, :] < K), other=0.0).to(tl.float32)
        z = x * tl.load(Inv + i, i < N, other=0.0)[:, None]
        if BF16:
            z = z.to(tl.bfloat16).to(tl.float32)
        for k in tl.static_range(4):
            dl = tl.load(DL + k * N + i, i < N, other=0.0)
            dw = tl.sum(z * dl[:, None], 0)
            tl.store(Part + (tl.program_id(0) * 4 + k) * K + j, dw, j < K)

    @triton.jit
    def _hc_write_fwd(X, P, W0, W1, Delta, Y, D: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        mask = j < D
        off = i * (2 * D) + j
        x0 = tl.load(X + off, mask, other=0.0).to(tl.float32)
        x1 = tl.load(X + off + D, mask, other=0.0).to(tl.float32)
        delta = tl.load(Delta + i * D + j, mask, other=0.0).to(tl.float32)
        p = tl.load(P + i)
        q = 1.0 - p
        w0 = tl.load(W0 + i)
        w1 = tl.load(W1 + i)
        tl.store(Y + off, p * x0 + q * x1 + w0 * delta, mask)
        tl.store(Y + off + D, q * x0 + p * x1 + w1 * delta, mask)

    @triton.jit
    def _hc_write_bwd(X, P, W0, W1, Delta, DY, DX, DP, DW0, DW1, DDelta,
                      D: tl.constexpr, BLOCK: tl.constexpr, BF16_DELTA: tl.constexpr):
        i = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        mask = j < D
        off = i * (2 * D) + j
        x0 = tl.load(X + off, mask, other=0.0).to(tl.float32)
        x1 = tl.load(X + off + D, mask, other=0.0).to(tl.float32)
        g0 = tl.load(DY + off, mask, other=0.0).to(tl.float32)
        g1 = tl.load(DY + off + D, mask, other=0.0).to(tl.float32)
        delta = tl.load(Delta + i * D + j, mask, other=0.0).to(tl.float32)
        p = tl.load(P + i)
        q = 1.0 - p
        d0 = tl.load(W0 + i) * g0
        d1 = tl.load(W1 + i) * g1
        if BF16_DELTA:
            d0 = d0.to(tl.bfloat16).to(tl.float32)
            d1 = d1.to(tl.bfloat16).to(tl.float32)
        tl.store(DX + off, p * g0 + q * g1, mask)
        tl.store(DX + off + D, q * g0 + p * g1, mask)
        tl.store(DP + i, tl.sum((g0 - g1) * (x0 - x1), 0))
        tl.store(DW0 + i, tl.sum(g0 * delta, 0))
        tl.store(DW1 + i, tl.sum(g1 * delta, 0))
        tl.store(DDelta + i * D + j, d0 + d1, mask)

    @triton.jit
    def _canon_fwd(X, W, Rel, Y, M: tl.constexpr, T: tl.constexpr, D: tl.constexpr,
                   BM: tl.constexpr, BD: tl.constexpr):
        i = tl.program_id(0) * BM + tl.arange(0, BM)
        j = tl.program_id(1) * BD + tl.arange(0, BD)
        rel = tl.load(Rel + i, i < M, other=0)
        offset = i[:, None] * D + j[None, :]
        acc = tl.full((BM, BD), 0.0, tl.float32)
        for k in tl.static_range(4):
            keep = (i < M) & (i % T >= k)
            if k > 0:
                keep = keep & (rel >= k)
            v = tl.load(X + offset - k * D, keep[:, None] & (j[None, :] < D),
                        other=0.0).to(tl.float32)
            w = tl.load(W + k * D + j, j < D, other=0.0).to(tl.float32)
            acc += v * w[None, :]
        tl.store(Y + offset, acc, (i[:, None] < M) & (j[None, :] < D))

    @triton.jit
    def _canon_bwd(X, W, Rel, DY, DX, Part, M: tl.constexpr, T: tl.constexpr,
                   D: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
        i = tl.program_id(0) * BM + tl.arange(0, BM)
        j = tl.program_id(1) * BD + tl.arange(0, BD)
        offset = i[:, None] * D + j[None, :]
        mask = (i[:, None] < M) & (j[None, :] < D)
        x = tl.load(X + offset, mask, other=0.0).to(tl.float32)
        dx = tl.full((BM, BD), 0.0, tl.float32)
        # A source contributes only to future destinations with enough history.
        for k in tl.static_range(4):
            keep = (i < M) & (i % T + k < T)
            rel = tl.load(Rel + i + k, keep, other=0)
            valid = keep
            if k > 0:
                valid = keep & (rel >= k)
            g = tl.load(DY + offset + k * D, valid[:, None] & (j[None, :] < D),
                        other=0.0).to(tl.float32)
            w = tl.load(W + k * D + j, j < D, other=0.0).to(tl.float32)
            dx += g * w[None, :]
            dw = tl.sum(x * g, 0)
            tl.store(Part + (tl.program_id(0) * 4 + k) * D + j, dw, j < D)
        tl.store(DX + offset, dx, mask)


class _ReadHC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bf16):
        d = x.size(-1)
        n = x.numel() // (2 * d)
        ctx.fast = HAS_TRITON and x.is_cuda and d <= 4096 and n > 0
        ctx.bf16 = bf16
        if ctx.fast:
            y = x.new_empty((*x.shape[:-2], d))
            ctrl = x.new_empty((4, *x.shape[:-2], 1))
            inv = x.new_empty(n)
            _hc_read_fwd[(n,)](x, weight, y, ctrl, inv, n, d, triton.next_power_of_2(d), bf16)
        else:
            flat = x.flatten(-2)
            inv = torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
            z = F.rms_norm(flat, (2 * d,), eps=1e-5)
            logits = F.linear(z, weight).float()
            mix, read, w0, w1 = logits.split(1, -1)
            a = read.sigmoid()
            ctrl = torch.stack(((mix + 3.0).sigmoid(), a, 2.0 * (w0 + 0.2).sigmoid(),
                                2.0 * (w1 - 0.2).sigmoid()))
            x0, x1 = x.unbind(-2)
            y = a * x0 + (1.0 - a) * x1
        ctx.save_for_backward(x, weight, ctrl, inv)
        return y, ctrl[0], ctrl[2], ctrl[3]

    @staticmethod
    def backward(ctx, dy, dp, dw0, dw1):
        x, weight, ctrl, inv = ctx.saved_tensors
        d, n = x.size(-1), inv.numel()
        if ctx.fast:
            dx = torch.empty_like(x)
            dl = x.new_empty((4, n))
            _hc_read_bwd[(n,)](x, weight, ctrl, inv, dy.contiguous(), dp.contiguous(),
                               dw0.contiguous(), dw1.contiguous(), dx, dl, n, d,
                               triton.next_power_of_2(d), ctx.bf16)
            part = x.new_empty((triton.cdiv(n, 64), 4, 2 * d))
            _hc_proj_grad[(part.size(0), triton.cdiv(2 * d, 64))](
                x, inv, dl, part, n, 2 * d, 64, 64, ctx.bf16
            )
            dw = part.sum(0)
            if ctx.bf16:
                dw = dw.bfloat16().float()
            return dx, dw, None
        p, a, w0, w1 = ctrl.unbind()
        x0, x1 = x.unbind(-2)
        da = (dy * x0).sum(-1, True) - (dy * x1).sum(-1, True)
        sigmoid_grad = torch.ops.aten.sigmoid_backward.default
        dl = torch.cat((sigmoid_grad(dp, p), sigmoid_grad(da, a),
                        sigmoid_grad(2.0 * dw0, 0.5 * w0),
                        sigmoid_grad(2.0 * dw1, 0.5 * w1)), -1)
        with torch.autocast(x.device.type, enabled=False):
            z = F.rms_norm(x.flatten(-2), (2 * d,), eps=1e-5)
            dtype = torch.bfloat16 if ctx.bf16 else x.dtype
            dl = dl.to(dtype)
            dz = (dl @ weight.to(dtype)).float()
            dw = dl.reshape(-1, 4).T @ z.to(dtype).reshape(-1, 2 * d)
            flat = x.flatten(-2)
            dinv = (dz * flat).sum(-1, keepdim=True)
            dx = dz * inv + (-0.5 * dinv * inv.pow(3) / (2 * d)) * (2.0 * flat)
        return dx.view_as(x) + torch.stack((dy * a, dy * (1.0 - a)), -2), dw.float(), None


class _WriteHC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, w0, w1, delta):
        ctx.save_for_backward(x, p, w0, w1, delta)
        d = x.size(-1)
        ctx.fast = HAS_TRITON and x.is_cuda and d <= 4096 and p.numel() > 0
        if ctx.fast:
            y = torch.empty_like(x)
            _hc_write_fwd[(p.numel(),)](x, p, w0, w1, delta, y, d, triton.next_power_of_2(d))
            return y
        x0, x1 = x.unbind(-2)
        q = 1.0 - p
        return torch.stack((p * x0 + q * x1 + w0 * delta, q * x0 + p * x1 + w1 * delta), -2)

    @staticmethod
    def backward(ctx, dy):
        x, p, w0, w1, delta = ctx.saved_tensors
        if ctx.fast:
            d = x.size(-1)
            dx, dp, dw0, dw1, dd = (torch.empty_like(t) for t in (x, p, w0, w1, delta))
            _hc_write_bwd[(p.numel(),)](x, p, w0, w1, delta, dy.contiguous(), dx, dp, dw0,
                                        dw1, dd, d, triton.next_power_of_2(d),
                                        delta.dtype == torch.bfloat16)
            return dx, dp, dw0, dw1, dd
        x0, x1 = x.unbind(-2)
        g0, g1 = dy.unbind(-2)
        q = 1.0 - p
        dx = torch.stack((g0 * p + g1 * q, g0 * q + g1 * p), -2)
        dp = (((g1 * x1).sum(-1, True) + (g0 * x0).sum(-1, True))
              - ((g1 * x0).sum(-1, True) + (g0 * x1).sum(-1, True)))
        dd = (g0 * w0).to(delta.dtype) + (g1 * w1).to(delta.dtype)
        return dx, dp, (g0 * delta).sum(-1, True), (g1 * delta).sum(-1, True), dd


class _Canon(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, rel):
        ctx.save_for_backward(x, weight, rel)
        m, t, d = rel.numel(), x.size(1), x.size(2)
        ctx.fast = HAS_TRITON and x.is_cuda and m > 0
        if ctx.fast:
            y = torch.empty_like(x, dtype=torch.promote_types(x.dtype, weight.dtype))
            _canon_fwd[(triton.cdiv(m, 16), triton.cdiv(d, 128))](x, weight, rel, y, m, t, d, 16, 128)
            return y
        hist = F.pad(x, (0, 0, 3, 0))
        y = x * weight[0]
        for k in range(1, 4):
            y = y + torch.where(rel[..., None] >= k, hist[:, 3-k:3-k+t], 0.0) * weight[k]
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, rel = ctx.saved_tensors
        m, t, d = rel.numel(), x.size(1), x.size(2)
        if ctx.fast:
            dx = torch.empty_like(x)
            part = x.new_empty((triton.cdiv(m, 32), 4, d), dtype=torch.float32)
            _canon_bwd[(part.size(0), triton.cdiv(d, 64))](
                x, weight, rel, dy.contiguous(), dx, part, m, t, d, 32, 64
            )
            return dx, part.sum(0).to(weight.dtype), None
        dx = dy * weight[0]
        dw = [(dy * x).sum((0, 1))]
        for k in range(1, 4):
            valid = rel[..., None] >= k
            src = F.pad(x, (0, 0, k, 0))[:, :t]
            dw.append((dy * torch.where(valid, src, 0.0)).sum((0, 1)))
            g = torch.where(valid, dy * weight[k], 0.0)
            dx = dx + F.pad(g, (0, 0, 0, k))[:, k:]
        return dx.to(x.dtype), torch.stack(dw).to(weight.dtype), None


def triton_hc_read(streams, weight):
    """Return read, (mix, write0, write1) given the FP32 [4, 2*d] projection."""
    if streams.size(-2) != 2 or weight.shape != (4, 2 * streams.size(-1)):
        raise ValueError("invalid two-stream projection")
    if streams.dtype != torch.float32 or weight.dtype != torch.float32:
        raise TypeError("mHC uses FP32 residuals and master weights")
    device = streams.device.type
    bf16 = torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) == torch.bfloat16
    y, p, w0, w1 = _ReadHC.apply(streams.contiguous(), weight.contiguous(), bf16)
    return y, (p, w0, w1)


def triton_hc_write(streams, controls, delta):
    """Apply the symmetric doubly stochastic transition and branch increment."""
    p, w0, w1 = controls
    if (streams.size(-2) != 2 or delta.shape != (*streams.shape[:-2], streams.size(-1))
            or any(t.shape != (*streams.shape[:-2], 1) for t in controls)):
        raise ValueError("invalid write shapes")
    return _WriteHC.apply(streams.contiguous(), p.contiguous(), w0.contiguous(),
                          w1.contiguous(), delta.contiguous())


def triton_canon_conv(x, weight, rel):
    """Apply four causal depthwise taps, in lag order, without crossing BOS."""
    if x.ndim != 3 or rel.shape != x.shape[:-1] or weight.shape != (4, x.size(-1)):
        raise ValueError("expected [B,T,D], [4,D], [B,T]")
    return _Canon.apply(x.contiguous(), weight.contiguous(), rel.contiguous())


_original_hc = v11_frontier.HyperConnection.forward
_original_canon = v11_frontier.CanonConv.forward


def _read_module(self, x):
    if not self.training or x.dtype != torch.float32 or self.proj.weight.dtype != torch.float32:
        return _original_hc(self, x)
    return triton_hc_read(x, self.proj.weight)


def _canon_module(self, x, rel, cache=None, layer=0, branch=0):
    if cache is not None or not self.training:
        return _original_canon(self, x, rel, cache, layer, branch)
    return triton_canon_conv(x, self.weight, rel)


@contextlib.contextmanager
def fused_frontier_context(enabled=True):
    """Patch the class methods used by both FrontierBlock and CrossBus."""
    if not enabled:
        yield
        return
    with (patch.object(v11_frontier.HyperConnection, "forward", _read_module),
          patch.object(v11_frontier.HyperConnection, "write", staticmethod(triton_hc_write)),
          patch.object(v11_frontier.CanonConv, "forward", _canon_module)):
        yield


# PyTorch v2.14.1+cu130: v11_dispatch.grouped_rows lines 153/155 call
# F.grouped_mm. The CUDA GroupedBlas.cpp fast path uses
# scaled_mm_arch_allowed(true, true) (major 9 or 10 only). On sm_120
# GroupedMMUtils.h::_grouped_mm_fallback reads offs.value().cpu() for
# both 2D x 3D and 2D x 2D. That D2H copy cannot be captured. Pinning
# the *training inputs* cannot fix an internal allocation in this fallback.
# Keep the entire ragged calculation, including dW, on the device.
if HAS_TRITON:
    @triton.jit
    def _group_mm(X, W, Ends, TileEnds, Y, SX, SW, FP8: tl.constexpr,
                  E: tl.constexpr, E_PAD: tl.constexpr,
                  K: tl.constexpr, N: tl.constexpr, TRANSPOSE: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        tile = tl.program_id(0)
        groups = tl.arange(0, E_PAD)
        limits = tl.load(TileEnds + groups, groups < E, other=2147483647)
        e = tl.sum((tile >= limits).to(tl.int32), 0)
        if e < E:
            first = tl.load(Ends + e - 1, e > 0, other=0)
            last = tl.load(Ends + e)
            prev = tl.load(TileEnds + e - 1, e > 0, other=0)
            m = first + (tile - prev) * BM + tl.arange(0, BM)
            n = tl.program_id(1) * BN + tl.arange(0, BN)
            acc = tl.full((BM, BN), 0.0, tl.float32)
            for block in range(0, tl.cdiv(K, BK)):
                k = block * BK + tl.arange(0, BK)
                a = tl.load(X + m[:, None] * K + k[None, :],
                            (m[:, None] < last) & (k[None, :] < K), other=0.0)
                if TRANSPOSE:
                    stride = k[:, None] * N + n[None, :]
                else:
                    stride = n[None, :] * K + k[:, None]
                b = tl.load(W + e * K * N + stride,
                            (k[:, None] < K) & (n[None, :] < N), other=0.0)
                acc = tl.dot(a, b, acc)
            if FP8:
                sx = tl.load(SX + m, m < last, other=0.0)
                sw = tl.load(SW + e * N + n, n < N, other=0.0)
                acc = acc * sx[:, None] * sw[None, :]
            tl.store(Y + m[:, None] * N + n[None, :], acc,
                     (m[:, None] < last) & (n[None, :] < N))

    @triton.jit
    def _group_dw(X, DY, Ends, DW, K: tl.constexpr, N: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        e = tl.program_id(2)
        first = tl.load(Ends + e - 1, e > 0, other=0)
        last = tl.load(Ends + e)
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        acc = tl.full((BN, BK), 0.0, tl.float32)
        for start in range(first, last, BM):
            m = start + tl.arange(0, BM)
            gy = tl.load(DY + m[:, None] * N + n[None, :],
                         (m[:, None] < last) & (n[None, :] < N), other=0.0)
            x = tl.load(X + m[:, None] * K + k[None, :],
                        (m[:, None] < last) & (k[None, :] < K), other=0.0)
            acc = tl.dot(tl.trans(gy), x, acc)
        tl.store(DW + e * N * K + n[:, None] * K + k[None, :], acc,
                 (n[:, None] < N) & (k[None, :] < K))


def _tile_ends(counts):
    return ((counts + 63) // 64).cumsum(0, dtype=torch.int32)


def _device_product(x, weight, ends, tiles, transpose=False, padded=False, fp8=False):
    m, k = x.shape
    e = weight.size(0)
    n = weight.size(2) if transpose else weight.size(1)
    # sum(ceil(count_i / BM)) <= floor((m + E * (BM - 1)) / BM).
    # Program IDs beyond the live extent do no work, including empty experts.
    y = x.new_zeros((m, n)) if padded else x.new_empty((m, n))
    if fp8:
        # Only the forward projections use E4M3. Adjoint products use the
        # unquantized BF16 inputs, including the empty-expert dW path.
        x, sx = _quantize(x, True)
        weight, sw = _quantize(weight, True)
    else:
        sx, sw = None, None
    _group_mm[((m + 63 * e) // 64, triton.cdiv(n, 128))](
        x, weight, ends, tiles, y, sx, sw, fp8, e, triton.next_power_of_2(e), k, n, transpose,
        64, 128, 64, num_warps=4, num_stages=3
    )
    return y


def _device_gradients(x, weight, ends, tiles, dy, padded=False):
    dy = dy.contiguous()
    e, n, k = weight.shape
    dx = _device_product(dy, weight, ends, tiles, transpose=True, padded=padded)
    dw = torch.empty_like(weight)
    _group_dw[(triton.cdiv(n, 64), triton.cdiv(k, 64), e)](
        x, dy, ends, dw, k, n, 64, 64, 64, num_warps=4, num_stages=3
    )
    return dx, dw


class _RaggedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, ends, tiles, fp8):
        ctx.save_for_backward(x, weight, ends, tiles)
        return _device_product(x, weight, ends, tiles, fp8=fp8)

    @staticmethod
    def backward(ctx, dy):
        x, weight, ends, tiles = ctx.saved_tensors
        dx, dw = _device_gradients(x, weight, ends, tiles, dy)
        return dx, dw, None, None, None


def _safe_tiled(rows, which, rank, counts, up, down):
    """Same dropless tiling as V11, with a device-only work counter."""
    tiles, height = v11_dispatch.tile_geometry(len(rows), len(up))
    blocks = (counts + height - 1) // height
    ends = blocks.cumsum(0)
    offset = (ends - blocks).index_select(0, which) * height + rank
    ids = torch.arange(tiles, device=rows.device)
    owner = torch.where(ids < ends[-1], (ids[:, None] >= ends[None, :]).sum(-1), 0)
    packed = rows.new_zeros(tiles * height, rows.size(1)).index_copy(0, offset, rows)
    a = torch.bmm(packed.view(tiles, height, -1), up.index_select(0, owner).mT)
    y = torch.bmm(_expert_activation(a, down.size(-1)), down.index_select(0, owner).mT)
    return y.flatten(0, 1).index_select(0, offset), counts.new_full((), tiles * height)


def _safe_padded_k(rows, which, rank, counts, up, down, cap, k, *, trial=False):
    if cap < 1 or (trial and len(up) * cap < len(rows)):
        raise ValueError("invalid static expert capacity")
    overflow = counts.max() > cap
    slot = which * cap + rank
    if cap < len(rows) // k:
        if not trial:
            # Decoding/eager overflow is deliberately outside graph capture.
            return _original_padded_k(rows, which, rank, counts, up, down, cap, k, trial=False)
        slot = torch.where(overflow, torch.arange(len(rows), device=rows.device), slot)
        rows = torch.where(overflow, 0.0, rows)
    packed = rows.new_zeros(len(up) * cap, rows.size(-1)).index_copy(0, slot, rows)
    a = torch.bmm(packed.view(len(up), cap, -1), up.mT)
    y = torch.bmm(_expert_activation(a, down.size(-1)), down.mT)
    return y.flatten(0, 1).index_select(0, slot), overflow, counts.new_full((), len(up) * cap)


def _safe_padded(rows, which, rank, counts, up, down, cap, *, trial=False):
    return _safe_padded_k(rows, which, rank, counts, up, down, cap, v11_dispatch.TOP_K, trial=trial)


_original_padded_k = v25_arms._padded_rows_k


def _graph_grouped_rows(rows, which, rank, counts, up, down, *, kernel=None, fp8=False):
    if kernel is not None:
        return _packed_rows(rows, which, rank, counts, up, down, kernel=kernel)
    with torch.autocast(rows.device.type, enabled=False):
        if not HAS_TRITON or not rows.is_cuda:
            return _safe_tiled(rows, which, rank, counts, up, down)
        ends = counts.cumsum(0, dtype=torch.int32)
        tiles = _tile_ends(counts)
        # Sorted real rows are contiguous. No padded workspace or ignored tail.
        a = _RaggedLinear.apply(rows.contiguous(), up.contiguous(), ends, tiles, fp8)
        hidden = _expert_activation(a, down.size(-1))
        y = _RaggedLinear.apply(hidden.contiguous(), down.contiguous(), ends, tiles, fp8)
        return y, ends[-1].long()


# FP8. torchao 0.10 wraps a tensor with an axiswise scale and then encounters
# aten._to_copy under BF16 autocast. Its axiswise subclass cannot implement that
# conversion. Cast plain tensors first, with FP32 parameters still owned by V25.
# Only the explicit GEMM operands become FP8. No subclass or global AMP patch.
def _quantize(x, rowwise):
    f = x.float()
    peak = f.abs().amax(dim=-1, keepdim=True) if rowwise else f.abs().amax().reshape(1)
    scale = peak.clamp_min(1.0e-12) / 448.0
    q = (f / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def _scaled_linear(x, weight, mode):
    a, sa = _quantize(x, mode != "tensorwise")
    b, sb = _quantize(weight, mode != "tensorwise")
    if mode == "rowwise_outer":
        # Some builds reject cuBLASLt vector scales on sm_120. Keep true
        # row quantization, using a tensorwise FP8 GEMM and an outer rescale.
        unit = sa.new_ones(1)
        raw = torch._scaled_mm(a, b.T, scale_a=unit, scale_b=unit, out_dtype=torch.bfloat16)
        return (raw.float() * sa * sb.T).bfloat16()
    if mode == "rowwise":
        sb = sb.T.contiguous()
    return torch._scaled_mm(a, b.T, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)


class _FP8Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, mode):
        ctx.mode = mode
        ctx.save_for_backward(x, weight)
        return _scaled_linear(x, weight, mode)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        # Requantize along each new contraction axis. Reusing the forward
        # row scales on transposed inputs would give incorrect gradients.
        with torch.autocast(dy.device.type, enabled=False):
            dx = _scaled_linear(dy, weight.T, ctx.mode)
            dw = _scaled_linear(dy.T, x.T, ctx.mode)
        return dx, dw, None


class _FP8Linear(nn.Linear):
    def __init__(self, base, mode):
        nn.Module.__init__(self)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight = base.weight
        self.register_parameter("bias", base.bias)
        self.mode = mode
        self.train(base.training)

    def forward(self, x):
        rows = x.numel() // self.in_features
        if not (x.is_cuda and self.training and rows > 0 and rows % 16 == 0
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16):
            return F.linear(x, self.weight, self.bias)
        with torch.autocast("cuda", enabled=False):
            flat = x.reshape(rows, self.in_features).bfloat16()
            out = _FP8Product.apply(flat, self.weight.bfloat16(), self.mode)
            if self.bias is not None:
                out = out + self.bias.bfloat16()
            return out.view(*x.shape[:-1], self.out_features)


def _qualify_trunk(device, recipe, shapes):
    """Probe the three GEMM orientations once outside tracing and capture."""
    rng = torch.Generator(device=device).manual_seed(4103)
    modes = ("rowwise", "rowwise_outer") if recipe == "rowwise" else (recipe,)
    reasons = []
    for mode in modes:
        try:
            with torch.enable_grad(), torch.autocast(device.type, enabled=False):
                for out_dim, in_dim in sorted(shapes):
                    x = torch.randn(256, in_dim, generator=rng, device=device).bfloat16().requires_grad_()
                    w = torch.randn(out_dim, in_dim, generator=rng, device=device).bfloat16().requires_grad_()
                    dy = torch.randn(256, out_dim, generator=rng, device=device).bfloat16()
                    ref = F.linear(x, w)
                    y = _FP8Product.apply(x, w, mode)
                    _check_products((y, *torch.autograd.grad(y, (x, w), dy)),
                                    (ref, *torch.autograd.grad(ref, (x, w), dy)), 0.09)
            return mode, reasons
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, ValueError, NotImplementedError) as exc:
            torch.cuda.synchronize(device)
            reasons.append(f"{mode}: {str(exc)[:240]}")
    raise RuntimeError(f"No qualified FP8 trunk path: {reasons}")


def apply_blackwell_fp8_v2(model, recipe="rowwise"):
    """Install only eligible trunk modules, retaining optimizer parameter identity."""
    if recipe not in ("tensorwise", "rowwise"):
        raise ValueError("use tensorwise or rowwise")
    selected = []
    for name, module in model.named_modules():
        if not turbo.TRUNK_FP8_RE.fullmatch(name) or not isinstance(module, nn.Linear):
            continue
        if module.in_features % 16 or module.out_features % 16 or module.weight.dtype != torch.float32:
            continue
        parent, attr = name.rsplit(".", 1)
        owner = model.get_submodule(parent)
        if attr == "kv" and getattr(owner, "bus_attn", None) is not None:
            continue  # CrossBus uses two independent weight slices.
        selected.append((name, owner, attr, module))
    mode, reasons = recipe, []
    if selected and selected[0][3].weight.is_cuda:
        shapes = {tuple(m.weight.shape) for _, _, _, m in selected}
        mode, reasons = _qualify_trunk(selected[0][3].weight.device, recipe, shapes)
    for _, parent, attr, base in selected:
        setattr(parent, attr, _FP8Linear(base, mode))
    return dict(recipe=recipe, mode=mode, converted_count=len(selected),
                converted_layers=[item[0] for item in selected], fallback=reasons,
                active_cuda=bool(selected and selected[0][3].weight.is_cuda))


def _expert_activation(a, width):
    if a.size(-1) == width:
        return F.relu(a).square()
    if a.size(-1) == 2 * width:
        gate, value = a.chunk(2, -1)
        return F.silu(gate) * value
    raise ValueError("invalid expert projection dimensions")


def _native_scaled(x, weight, ends):
    a, sa = _quantize(x, True)
    b, sb = _quantize(weight, True)
    # [M,K] x [E,K,N] takes contiguous FP32 decode scales [M] and [E,N].
    recipe = F.ScalingType.RowWise
    return F.scaled_grouped_mm(a, b.mT, sa.squeeze(-1), recipe, sb.squeeze(-1), recipe,
                               offs=ends, output_dtype=torch.bfloat16)


class _NativeFP8Group(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, ends, tiles, graph):
        ctx.save_for_backward(x, weight, ends, tiles)
        ctx.graph = graph
        return _native_scaled(x, weight, ends)

    @staticmethod
    def backward(ctx, dy):
        # The public scaled_grouped_mm op need not expose autograd. Take
        # high-precision straight-through adjoints on the same aligned groups.
        x, weight, ends, tiles = ctx.saved_tensors
        with torch.autocast(dy.device.type, enabled=False):
            if ctx.graph:
                dx, dw = _device_gradients(x, weight, ends, tiles, dy, padded=True)
            else:
                g = dy.contiguous()
                dx = F.grouped_mm(g, weight, offs=ends)
                dx = torch.where(torch.arange(len(x), device=x.device)[:, None] < ends[-1], dx, 0.0)
                dw = F.grouped_mm(g.T, x, offs=ends)
        return dx, dw, None, None, None


def _packed_rows(rows, which, rank, counts, up, down, *, fp8=False, graph=False, kernel=None):
    """Native BF16 or qualified FP8, with a masked tail in both projections."""
    ends, pos, extent = v11_dispatch.group_plan(counts, which, rank)
    sizes = ((counts + 15) // 16).clamp_min(1) * 16
    tiles = _tile_ends(sizes) if fp8 and graph else ends

    def product(a, w):
        if fp8:
            return _NativeFP8Group.apply(a, w, ends, tiles, graph)
        if kernel is not None:
            return kernel(a, w.mT, offs=ends)
        return F.grouped_mm(a, w.mT, offs=ends)

    with torch.autocast(rows.device.type, enabled=False):
        packed = rows.new_zeros(extent, rows.size(1)).index_copy(0, pos, rows)
        mask = torch.arange(extent, device=rows.device)[:, None] < ends[-1]
        a = torch.where(mask, product(packed, up), 0.0)
        hidden = _expert_activation(a, down.size(-1)).contiguous()
        out = product(hidden, down)
        return out.index_select(0, pos), ends[-1].long()


def _check_products(actual, expected, limit):
    errors = []
    for label, got, ref in zip(("Y", "dX", "dW", "dDown"), actual, expected):
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise ValueError(f"{label} shape or dtype mismatch")
        err = float((got.detach().float() - ref.detach().float()).norm()
                    / ref.detach().float().norm().clamp_min(1e-12))
        if not math.isfinite(err) or err > limit:
            raise ValueError(f"{label} relative L2 {err:.6g} > {limit}")
        errors.append(err)
    return tuple(errors)


@dataclass(frozen=True)
class GroupedQualification:
    path: str
    device: torch.device
    # (assignments, experts, input width, projected width, hidden width)
    shape: tuple
    graph: bool
    compiled: bool
    cases: tuple = ()
    reason: str = ""

    def accepts(self, rows, up, down, graph):
        return (self.path in ("native_fp8", "triton_fp8") and self.device.type == "cuda"
                and (self.path != "triton_fp8" or (graph and HAS_TRITON))
                and rows.device == up.device == down.device == self.device
                and self.graph == graph and (not graph or self.compiled)
                and len(self.cases) == 3
                and self.shape == (len(rows), len(up), rows.size(-1), up.size(1), down.size(-1))
                and up.size(-1) == down.size(1) == rows.size(1) and len(up) == len(down))


def _qualify_cases(device, shape, top_k, path, graph, compile_model):
    import v25_pilot

    assignments, experts, d, proj, width = shape
    if device.type != "cuda" or min(shape) <= 0 or d % 16 or width % 16:
        raise ValueError("qualification requires aligned CUDA matrices")
    if graph and not HAS_TRITON:
        raise RuntimeError("graph-safe grouped training needs Triton")
    gen = torch.Generator(device=device).manual_seed(4103 + experts)

    def product(x, up, down, which, rank, counts):
        args = x.bfloat16(), which, rank, counts, up.bfloat16(), down.bfloat16()
        if path in ("triton_bf16", "triton_fp8"):
            return _graph_grouped_rows(*args, fp8=path == "triton_fp8")[0]
        return _packed_rows(*args, fp8=path == "native_fp8", graph=graph)[0]

    candidates = [("eager", product)]
    if compile_model:
        candidates.append(("compiled", torch.compile(
            product, dynamic=False, fullgraph=True, options={"triton.cudagraphs": graph}
        )))
    cases = []
    for name, sizes in v25_pilot.preflight_cases_v25(assignments // top_k, experts, top_k).items():
        counts = torch.tensor(sizes, device=device, dtype=torch.long)
        which = torch.arange(experts, device=device).repeat_interleave(counts, output_size=sum(sizes))
        rank = torch.arange(sum(sizes), device=device) - (counts.cumsum(0) - counts)[which]

        def rand(*dims):
            return torch.randn(*dims, device=device, generator=gen)

        args = (rand(len(which), d).requires_grad_(),
                (rand(experts, proj, d) / math.sqrt(d)).requires_grad_(),
                (rand(experts, d, width) / math.sqrt(width)).requires_grad_())
        dy = rand(len(which), d).bfloat16()
        x, up, down = (t.bfloat16() for t in args)
        reference = torch.cat([
            F.linear(_expert_activation(F.linear(xe, u), width), v)
            for xe, u, v in zip(x.split(sizes), up, down, strict=True)
        ])
        expected = (reference.detach(), *torch.autograd.grad(reference, args, dy))
        worst = 0.0
        for backend, fn in candidates:
            # Warmup, record, replay. Balanced and collapsed have equal
            # extent but different cumulative offsets and empty groups.
            for _ in range(3 if graph and backend == "compiled" else 1):
                if graph and backend == "compiled":
                    torch.compiler.cudagraph_mark_step_begin()
                y = fn(*args, which, rank, counts)
                actual = (y.detach(), *torch.autograd.grad(y, args, dy))
                errors = _check_products(actual, expected, 0.16 if path.endswith("_fp8") else 0.02)
                for grad in actual[2:]:
                    if bool(grad[counts == 0].count_nonzero()):
                        raise ValueError("nonzero weight gradient for an empty expert")
                worst = max(worst, *errors)
                del actual, y, grad
        cases.append((name, worst))
        del args, dy, expected, reference, x, up, down
    return tuple(cases)


def qualify_grouped(device, experts, dim, width, top_k, tokens, *, gated=False,
                    fp8=False, graph=False, compile_model=True):
    """Prove BF16 first, then try FP8. Never promote a CPU or forward-only probe.

    Stock PyTorch 2.14.1 checks major 9/10 for native scaled grouped MM.
    Keep the real probe for builds with new backends. Runtime failures during
    training are never swallowed. Only preflight may select a fallback.
    """
    device = torch.device(device)
    shape = (tokens * top_k, experts, dim, width * (2 if gated else 1), width)
    if device.type != "cuda":
        return GroupedQualification("cpu_reference", device, shape, graph, False,
                                    reason="CPU cannot certify CUDA kernels")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    bf16 = "triton_bf16" if graph else "native_bf16"
    with torch.enable_grad(), torch.autocast(device.type, enabled=False):
        cases = _qualify_cases(device, shape, top_k, bf16, graph, compile_model)
        reason = ""
        if fp8:
            try:
                if not callable(getattr(F, "scaled_grouped_mm", None)):
                    raise RuntimeError("F.scaled_grouped_mm unavailable")
                if graph and not compile_model:
                    raise RuntimeError("FP8 capture needs compiled qualification")
                qualified = _qualify_cases(device, shape, top_k, "native_fp8", graph, compile_model)
                return GroupedQualification("native_fp8", device, shape, graph, compile_model, qualified)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                torch.cuda.synchronize(device)  # Propagate a poisoned context.
                reason = f"{type(exc).__name__}: {str(exc)[:320]}"
        return GroupedQualification(bf16, device, shape, graph, compile_model, cases, reason)


def qualify_triton_fp8(bf16, top_k):
    """Independent optional FP8 candidate for sm_120 when ATen rejects FP8.

    A failed native preflight only authorizes BF16. This variant must pass
    its own forward, dX, dW and replay tests before it can replace that path.
    """
    if not (bf16.path == "triton_bf16" and bf16.graph and bf16.compiled and len(bf16.cases) == 3
            and bf16.device.type == "cuda" and HAS_TRITON):
        raise ValueError("a graph-qualified Triton BF16 fallback is required")
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        try:
            cases = _qualify_cases(bf16.device, bf16.shape, top_k, "triton_fp8", True, True)
            return GroupedQualification("triton_fp8", bf16.device, bf16.shape, True, True, cases,
                                        bf16.reason)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            torch.cuda.synchronize(bf16.device)
            why = f"{bf16.reason} | Triton FP8: {type(exc).__name__}: {str(exc)[:240]}"
            return GroupedQualification("triton_bf16", bf16.device, bf16.shape, True, True,
                                        bf16.cases, why)


def fp8_grouped_rows(rows, which, rank, counts, up, down, *, qualification=None, graph=False, kernel=None):
    """Drop-in dropless rows. FP8 requires an exact-device-and-shape preflight."""
    if kernel is not None:
        return _packed_rows(rows, which, rank, counts, up, down, kernel=kernel)
    if not rows.is_cuda:
        return _safe_tiled(rows, which, rank, counts, up, down)
    args = rows.bfloat16(), which, rank, counts, up.bfloat16(), down.bfloat16()
    if qualification is not None and qualification.accepts(rows, up, down, graph):
        if qualification.path == "triton_fp8":
            return _graph_grouped_rows(*args, fp8=True)
        return _packed_rows(*args, fp8=True, graph=graph)
    if graph:
        return _graph_grouped_rows(*args)
    return _packed_rows(*args)


class GraphInputs:
    """Stage input data, RNG draws and all FlexDocuments tensors before capture."""

    def __init__(self, model):
        self.model = model
        self.device = model.emb.weight.device
        for t in (*model.parameters(), *model.buffers()):
            if t.device != self.device:
                raise ValueError("move every parameter and buffer to the model device before capture")

    def _stage(self, t):
        if t.device == self.device:
            return t.contiguous()
        if t.device.type != "cpu" or self.device.type != "cuda":
            raise ValueError("invalid input device")
        src = t if t.is_pinned() else t.pin_memory()
        return src.to(self.device, non_blocking=True).contiguous()

    def prepare(self, x, y, draws=None):
        x, y = self._stage(x), self._stage(y)
        if draws is None:
            draws = (torch.rand(len(x), 1, 1, device=x.device), torch.rand(x.shape, device=x.device))
        else:
            draws = tuple(self._stage(t) for t in draws)
        rel, allowed = v11_core.masks(x, None, None, self.model.pack_documents)
        # flex_builder compiles mask construction separately. Inline only
        # the attention call inside the outer fullgraph. Keep the actual BOS
        # tensor in the mask closure, including a possible sliding window.
        def prepared_mask(mask):
            if not isinstance(mask, v11_core.FlexDocuments):
                return mask
            if mask.docs.device != self.device:
                raise ValueError("document IDs are on the wrong device")
            for t in mask.block.as_tuple():
                if isinstance(t, torch.Tensor) and t.device != self.device:
                    raise ValueError("FlexAttention BlockMask contains a host tensor")
            run = getattr(mask.run, "_torchdynamo_orig_callable", mask.run)
            return v11_core.FlexDocuments(mask.docs, mask.block, run, prepared_mask(mask.local))

        return x, y, (rel, prepared_mask(allowed)), draws


@contextlib.contextmanager
def cuda_graph_safe_context(model=None, *, qualification=None):
    """Cover compile, forward AND backward. No mutation of frozen sources.

    Call torch.compiler.cudagraph_mark_step_begin() before preparing each
    batch. Pass the four values from prepare() to training_graph_v25(model).
    Optimizer, validation, routing commits and host logging stay outside.
    """
    def grouped(rows, which, rank, counts, up, down, *, kernel=None):
        return fp8_grouped_rows(rows, which, rank, counts, up, down,
                                qualification=qualification, graph=True, kernel=kernel)

    with (patch.object(v11_dispatch, "grouped_rows", grouped),
          patch.object(v11_dispatch, "tiled_rows", _safe_tiled),
          patch.object(v11_dispatch, "padded_rows", _safe_padded),
          patch.object(v25_arms, "_padded_rows_k", _safe_padded_k)):
        yield GraphInputs(model) if model is not None else None
