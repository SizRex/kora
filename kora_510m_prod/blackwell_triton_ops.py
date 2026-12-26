"""Self-contained BF16 Blackwell Pass 2 kernels and consolidated NorMuon.

The ragged products never dispatch to the host-offset grouped GEMM fallback.
The CUDA and CPU paths share the physical parameter layout and optimizer keys.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

import _optim_math as reference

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
        a, b, c = reference.FAST_QUINTIC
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
                for fast, ref in zip(reference.FAST_QUINTIC, reference.REFINE_QUINTIC, strict=True)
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
            u = reference.normalize_rows(u, ema)
        w = torch.cat(weights, 0).float()
        if cwd:
            w = w - (lr * wd) * reference.cautious_source(w, u)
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


class ConsolidatedNorMuon(torch.optim.Optimizer):
    """Drop-in NorMuon. With missing gradients only active slices are packed."""

    def __init__(self, groups, *, compile_kernels=True):
        super().__init__(groups, dict(momentum=reference.MUON_MOMENTUM, weight_decay=0.03))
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


def sinkhorn_triton_direction(z, *, active=None):
    m, n = z.shape
    zf = z.float()
    rho = torch.linalg.vector_norm(zf, dim=1, keepdim=True)
    keep = rho > reference.BALANCE_TAU * rho.mean()
    if active is not None:
        keep = keep & active
    eps = reference.BALANCE_EPS
    u = (zf.masked_fill(~keep, 0.0) / (rho + eps)).contiguous()
    for _ in range(reference.BALANCE_K // 2):
        part = u.new_empty((triton.cdiv(m, 256), n))
        _sink_columns[(part.size(0), triton.cdiv(n, 32))](u, part, m, n, 256, 32)
        norms = part.sum(0).sqrt()
        out = torch.empty_like(u)
        _sink_rows[(m,)](u, norms, out, n, triton.next_power_of_2(n), eps,
                         num_warps=1 if n <= 128 else 4)
        u = out
    return u * math.sqrt(n)


def sinkhorn_triton_step(w, g, mom, lr, beta, wd, clean, tau_g):
    gf = g.float()
    momentum = mom.lerp(gf, 1.0 - beta)
    z = torch.lerp(gf, momentum, beta)
    active = None
    if clean:
        gn = torch.linalg.vector_norm(gf, dim=1, keepdim=True)
        active = gn > tau_g * gn.mean()
    direction = sinkhorn_triton_direction(z, active=active)
    wf = w.float()
    if wd:
        wf = wf - lr * wd * reference.cautious_source(wf, direction)
    return (wf - lr * direction).to(w.dtype), momentum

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
            y = torch.empty_like(x)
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

def _quantize(x, rowwise):
    f = x.float()
    peak = f.abs().amax(dim=-1, keepdim=True) if rowwise else f.abs().amax().reshape(1)
    scale = peak.clamp_min(1.0e-12) / 448.0
    q = (f / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


_COMPILED_RELU2 = None


def _relu2_fast(z):
    global _COMPILED_RELU2
    if _COMPILED_RELU2 is None:
        _COMPILED_RELU2 = torch.compile(
            lambda t: F.relu(t).square(), dynamic=False, options={"triton.cudagraphs": False}
        )
    return _COMPILED_RELU2(z)


def _supports_native_grouped_mm(device):
    if not hasattr(F, "grouped_mm") or device.type != "cuda":
        return False
    # Native CUTLASS/cuBLASLt grouped_mm fast path is capture-safe on Hopper (sm_90) and Blackwell B-series (sm_100);
    # sm_120 (RTX PRO 6000) stays on device-side Triton _RaggedLinear to avoid PyTorch D2H fallback.
    return torch.cuda.get_device_capability(device)[0] in (9, 10)


def grouped_relu2(rows, counts, up, down):
    """Two device-side ragged linear maps on contiguous expert-sorted rows."""
    if not HAS_TRITON or not rows.is_cuda:
        raise RuntimeError("The ragged product needs CUDA Triton")
    if up.shape != down.transpose(1, 2).shape or len(up) != counts.numel():
        raise ValueError("Invalid grouped ReLU-squared layout")
    ends = counts.cumsum(0, dtype=torch.int32)
    if _supports_native_grouped_mm(rows.device):
        with torch.autocast("cuda", enabled=False):
            r = rows.contiguous()
            dt = r.dtype
            # Native grouped_mm expects (M, K) @ (E, K, N); transpose(1, 2) is zero-copy column-major.
            h = F.grouped_mm(r, up.transpose(1, 2), offs=ends, out_dtype=dt)
            h = _relu2_fast(h)
            return F.grouped_mm(h, down.transpose(1, 2), offs=ends, out_dtype=dt)
    tiles = _tile_ends(counts)
    with torch.autocast("cuda", enabled=False):
        a = _RaggedLinear.apply(rows.contiguous(), up.contiguous(), ends, tiles, False)
        return _RaggedLinear.apply(_relu2_fast(a), down.contiguous(), ends, tiles, False)

