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
    def _sink_columns(U, Part, M, N: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr):
        i = tl.program_id(0) * BM + tl.arange(0, BM)
        j = tl.program_id(1) * BN + tl.arange(0, BN)
        u = tl.load(U + i[:, None] * N + j[None, :],
                    (i[:, None] < M) & (j[None, :] < N), other=0.0).to(tl.float32)
        tl.store(Part + tl.program_id(0) * N + j, tl.sum(u * u, 0), j < N)

    @triton.jit
    def _sink_rows(U, Norm, Out, M, N: tl.constexpr, BM: tl.constexpr,
                   BLOCK: tl.constexpr, EPS: tl.constexpr):
        # Fuse a column division with the following complete row reduction over BM rows.
        i = tl.program_id(0) * BM + tl.arange(0, BM)
        j = tl.arange(0, BLOCK)
        mask_i = i < M
        mask_j = j < N
        mask = mask_i[:, None] & mask_j[None, :]
        offset = i[:, None] * N + j[None, :]
        u = tl.load(U + offset, mask, other=0.0).to(tl.float32)
        norm = tl.load(Norm + j, mask_j, other=1.0).to(tl.float32)
        v = u / (norm[None, :] + EPS)
        row_norm = tl.sqrt(tl.sum(v * v, 1))
        tl.store(Out + offset, v / (row_norm[:, None] + EPS), mask)


def sinkhorn_triton_direction(z, *, active=None):
    m, n = z.shape
    zf = z.float()
    rho = torch.linalg.vector_norm(zf, dim=1, keepdim=True)
    keep = rho > reference.BALANCE_TAU * rho.mean()
    if active is not None:
        keep = keep & active
    eps = reference.BALANCE_EPS
    u = (zf.masked_fill(~keep, 0.0) / (rho + eps)).contiguous()
    buf = torch.empty_like(u)
    bm_col = 512 if m >= 512 else 256
    bn_col = 16 if n <= 16 else 32
    nw_col = 8 if bm_col >= 512 and bn_col >= 32 else 4
    part = u.new_empty((triton.cdiv(m, bm_col), n))
    block = triton.next_power_of_2(n)
    bm_row = 64 if n <= 64 else (16 if block <= 1024 else 4)
    nw_row = 4 if block <= 256 else 8
    grid_col = (part.size(0), triton.cdiv(n, bn_col))
    grid_row = (triton.cdiv(m, bm_row),)
    for _ in range(reference.BALANCE_K // 2):
        _sink_columns[grid_col](u, part, m, n, bm_col, bn_col, num_warps=nw_col)
        norms = part.sum(0).sqrt()
        _sink_rows[grid_row](u, norms, buf, m, n, bm_row, block, eps, num_warps=nw_row)
        u, buf = buf, u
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
    def _hc_read_rms_fwd(X, W, RW, Y, P, A, W0, W1, InvHC, InvRMS,
                         D: tl.constexpr, BLOCK: tl.constexpr,
                         EPS: tl.constexpr, BF16: tl.constexpr):
        i = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        mask = j < D
        off = i * (2 * D) + j
        x0 = tl.load(X + off, mask, other=0.0).to(tl.float32)
        x1 = tl.load(X + off + D, mask, other=0.0).to(tl.float32)
        inv_hc = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1, 0) / (2 * D) + 1.0e-5)
        z0, z1 = x0 * inv_hc, x1 * inv_hc
        if BF16:
            z0 = z0.to(tl.bfloat16).to(tl.float32)
            z1 = z1.to(tl.bfloat16).to(tl.float32)
        s0 = _hc_dot(W, j, mask, z0, z1, D, BF16)
        s1 = _hc_dot(W + 2 * D, j, mask, z0, z1, D, BF16)
        s2 = _hc_dot(W + 4 * D, j, mask, z0, z1, D, BF16)
        s3 = _hc_dot(W + 6 * D, j, mask, z0, z1, D, BF16)
        p = tl.sigmoid(s0 + 3.0)
        a = tl.sigmoid(s1)
        w0 = 2.0 * tl.sigmoid(s2 + 0.2)
        w1 = 2.0 * tl.sigmoid(s3 - 0.2)
        h = a * x0 + (1.0 - a) * x1
        inv_rms = tl.rsqrt(tl.sum(h * h, 0) / D + EPS)
        rw = tl.load(RW + j, mask, other=0.0).to(tl.float32)
        tl.store(Y + i * D + j, (h * inv_rms) * rw, mask)
        tl.store(P + i, p)
        tl.store(A + i, a)
        tl.store(W0 + i, w0)
        tl.store(W1 + i, w1)
        tl.store(InvHC + i, inv_hc)
        tl.store(InvRMS + i, inv_rms)

    @triton.jit
    def _hc_read_rms_bwd(X, W, RW, P, A, W0, W1, InvHC, InvRMS, DY, DP, DW0, DW1,
                         DX, DL, PartRW, N, D: tl.constexpr, BLOCK: tl.constexpr,
                         BM: tl.constexpr, BF16: tl.constexpr):
        pid = tl.program_id(0)
        start = pid * BM
        end = tl.minimum(start + BM, N)
        j = tl.arange(0, BLOCK)
        mask = j < D
        rw = tl.load(RW + j, mask, other=0.0).to(tl.float32)
        acc_drw = tl.full((BLOCK,), 0.0, tl.float32)
        for i in range(start, end):
            off = i * (2 * D) + j
            x0 = tl.load(X + off, mask, other=0.0).to(tl.float32)
            x1 = tl.load(X + off + D, mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + i * D + j, mask, other=0.0).to(tl.float32)
            inv_hc = tl.load(InvHC + i)
            inv_rms = tl.load(InvRMS + i)
            p = tl.load(P + i)
            a = tl.load(A + i)
            s0 = 0.5 * tl.load(W0 + i)
            s1 = 0.5 * tl.load(W1 + i)
            h = a * x0 + (1.0 - a) * x1
            h_hat = h * inv_rms
            acc_drw += dy * h_hat
            d_h_hat = dy * rw
            dot_rms = tl.sum(h_hat * d_h_hat, 0) / D
            dh = inv_rms * (d_h_hat - h_hat * dot_rms)
            d0 = tl.load(DP + i) * p * (1.0 - p)
            d1 = tl.sum(dh * (x0 - x1), 0) * a * (1.0 - a)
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
            z0, z1 = x0 * inv_hc, x1 * inv_hc
            proj = tl.sum(z0 * dz0 + z1 * dz1, 0) / (2 * D)
            tl.store(DX + off, a * dh + inv_hc * (dz0 - z0 * proj), mask)
            tl.store(DX + off + D, (1.0 - a) * dh + inv_hc * (dz1 - z1 * proj), mask)
        tl.store(PartRW + pid * D + j, acc_drw, mask)

    @triton.jit
    def _hc_write_read_rms_fwd(
        X, P0, W00, W01, Delta0, W1, RW1,
        XMid, PostH, P1, A1, W10, W11, InvHC1, InvRMS1,
        D: tl.constexpr, BLOCK: tl.constexpr,
        EPS: tl.constexpr, BF16: tl.constexpr,
    ):
        i = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        mask = j < D
        off = i * (2 * D) + j
        x0 = tl.load(X + off, mask, other=0.0).to(tl.float32)
        x1 = tl.load(X + off + D, mask, other=0.0).to(tl.float32)
        d0 = tl.load(Delta0 + i * D + j, mask, other=0.0).to(tl.float32)
        p0 = tl.load(P0 + i)
        q0 = 1.0 - p0
        w00 = tl.load(W00 + i)
        w01 = tl.load(W01 + i)
        y0 = p0 * x0 + q0 * x1 + w00 * d0
        y1 = q0 * x0 + p0 * x1 + w01 * d0
        tl.store(XMid + off, y0, mask)
        tl.store(XMid + off + D, y1, mask)

        inv_hc = tl.rsqrt(tl.sum(y0 * y0 + y1 * y1, 0) / (2 * D) + 1.0e-5)
        z0, z1 = y0 * inv_hc, y1 * inv_hc
        if BF16:
            z0 = z0.to(tl.bfloat16).to(tl.float32)
            z1 = z1.to(tl.bfloat16).to(tl.float32)
        s0 = _hc_dot(W1, j, mask, z0, z1, D, BF16)
        s1 = _hc_dot(W1 + 2 * D, j, mask, z0, z1, D, BF16)
        s2 = _hc_dot(W1 + 4 * D, j, mask, z0, z1, D, BF16)
        s3 = _hc_dot(W1 + 6 * D, j, mask, z0, z1, D, BF16)
        p1 = tl.sigmoid(s0 + 3.0)
        a1 = tl.sigmoid(s1)
        w10 = 2.0 * tl.sigmoid(s2 + 0.2)
        w11 = 2.0 * tl.sigmoid(s3 - 0.2)
        h = a1 * y0 + (1.0 - a1) * y1
        inv_rms = tl.rsqrt(tl.sum(h * h, 0) / D + EPS)
        rw1 = tl.load(RW1 + j, mask, other=0.0).to(tl.float32)
        tl.store(PostH + i * D + j, (h * inv_rms) * rw1, mask)
        tl.store(P1 + i, p1)
        tl.store(A1 + i, a1)
        tl.store(W10 + i, w10)
        tl.store(W11 + i, w11)
        tl.store(InvHC1 + i, inv_hc)
        tl.store(InvRMS1 + i, inv_rms)

    @triton.jit
    def _hc_write_read_rms_bwd(
        X, P0, W00, W01, Delta0, W1, RW1,
        P1, A1, W10, W11, InvHC1, InvRMS1,
        DYXMid, DYPostH, DP1, DW10, DW11,
        DX, DP0, DW00, DW01, DDelta0, DL1, PartRW1,
        N, D: tl.constexpr, BLOCK: tl.constexpr, BM: tl.constexpr,
        BF16_PROJ: tl.constexpr, BF16_DELTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        start = pid * BM
        end = tl.minimum(start + BM, N)
        j = tl.arange(0, BLOCK)
        mask = j < D
        rw1 = tl.load(RW1 + j, mask, other=0.0).to(tl.float32)
        acc_drw = tl.full((BLOCK,), 0.0, tl.float32)
        for i in range(start, end):
            off = i * (2 * D) + j
            x0 = tl.load(X + off, mask, other=0.0).to(tl.float32)
            x1 = tl.load(X + off + D, mask, other=0.0).to(tl.float32)
            delta0 = tl.load(Delta0 + i * D + j, mask, other=0.0).to(tl.float32)
            p0 = tl.load(P0 + i)
            q0 = 1.0 - p0
            w00 = tl.load(W00 + i)
            w01 = tl.load(W01 + i)
            y0 = p0 * x0 + q0 * x1 + w00 * delta0
            y1 = q0 * x0 + p0 * x1 + w01 * delta0

            dy_post = tl.load(DYPostH + i * D + j, mask, other=0.0).to(tl.float32)
            inv_hc = tl.load(InvHC1 + i)
            inv_rms = tl.load(InvRMS1 + i)
            p1 = tl.load(P1 + i)
            a1 = tl.load(A1 + i)
            s10 = 0.5 * tl.load(W10 + i)
            s11 = 0.5 * tl.load(W11 + i)
            h = a1 * y0 + (1.0 - a1) * y1
            h_hat = h * inv_rms
            acc_drw += dy_post * h_hat
            d_h_hat = dy_post * rw1
            dot_rms = tl.sum(h_hat * d_h_hat, 0) / D
            dh = inv_rms * (d_h_hat - h_hat * dot_rms)
            gp = tl.load(DP1 + i) * p1 * (1.0 - p1)
            ga = tl.sum(dh * (y0 - y1), 0) * a1 * (1.0 - a1)
            gw0 = 2.0 * tl.load(DW10 + i) * s10 * (1.0 - s10)
            gw1 = 2.0 * tl.load(DW11 + i) * s11 * (1.0 - s11)
            if BF16_PROJ:
                gp = gp.to(tl.bfloat16).to(tl.float32)
                ga = ga.to(tl.bfloat16).to(tl.float32)
                gw0 = gw0.to(tl.bfloat16).to(tl.float32)
                gw1 = gw1.to(tl.bfloat16).to(tl.float32)
            tl.store(DL1 + i, gp)
            tl.store(DL1 + N + i, ga)
            tl.store(DL1 + 2 * N + i, gw0)
            tl.store(DL1 + 3 * N + i, gw1)
            dz0 = tl.full((BLOCK,), 0.0, tl.float32)
            dz1 = tl.full((BLOCK,), 0.0, tl.float32)
            for k in tl.static_range(4):
                u = tl.load(W1 + 2 * k * D + j, mask, other=0.0).to(tl.float32)
                v = tl.load(W1 + (2 * k + 1) * D + j, mask, other=0.0).to(tl.float32)
                if BF16_PROJ:
                    u = u.to(tl.bfloat16).to(tl.float32)
                    v = v.to(tl.bfloat16).to(tl.float32)
                grad = (gp, ga, gw0, gw1)[k]
                dz0 += grad * u
                dz1 += grad * v
            if BF16_PROJ:
                dz0 = dz0.to(tl.bfloat16).to(tl.float32)
                dz1 = dz1.to(tl.bfloat16).to(tl.float32)
            z0, z1 = y0 * inv_hc, y1 * inv_hc
            proj = tl.sum(z0 * dz0 + z1 * dz1, 0) / (2 * D)
            # Fuse upstream dx_mid addition in registers before hc_write_bwd.
            g0 = tl.load(DYXMid + off, mask, other=0.0).to(tl.float32) + a1 * dh + inv_hc * (dz0 - z0 * proj)
            g1 = tl.load(DYXMid + off + D, mask, other=0.0).to(tl.float32) + (1.0 - a1) * dh + inv_hc * (dz1 - z1 * proj)
            dd0 = w00 * g0
            dd1 = w01 * g1
            if BF16_DELTA:
                dd0 = dd0.to(tl.bfloat16).to(tl.float32)
                dd1 = dd1.to(tl.bfloat16).to(tl.float32)
            tl.store(DX + off, p0 * g0 + q0 * g1, mask)
            tl.store(DX + off + D, q0 * g0 + p0 * g1, mask)
            tl.store(DP0 + i, tl.sum((g0 - g1) * (x0 - x1), 0))
            tl.store(DW00 + i, tl.sum(g0 * delta0, 0))
            tl.store(DW01 + i, tl.sum(g1 * delta0, 0))
            tl.store(DDelta0 + i * D + j, dd0 + dd1, mask)
        tl.store(PartRW1 + pid * D + j, acc_drw, mask)

    @triton.jit
    def _depth_route_fwd(
        H, Q, IdLogit, A0, A1, A2, A3, A4, Y, W, Scale,
        D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr,
        EPS: tl.constexpr, LOG_K: tl.constexpr,
    ):
        i = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        mask = j < D
        q = tl.load(Q + j, mask, other=0.0).to(tl.float32)
        null_logit = tl.load(IdLogit).to(tl.float32) + LOG_K
        off = i * D + j
        h = tl.load(H + off, mask, other=0.0).to(tl.float32)
        scale = tl.sqrt(tl.sum(h * h, 0) / D + EPS)
        a0 = tl.load(A0 + off, mask, other=0.0).to(tl.float32)
        s0 = tl.sum(a0 * q, 0)
        m = tl.maximum(null_logit, s0)
        if K > 1:
            a1 = tl.load(A1 + off, mask, other=0.0).to(tl.float32)
            s1 = tl.sum(a1 * q, 0)
            m = tl.maximum(m, s1)
        if K > 2:
            a2 = tl.load(A2 + off, mask, other=0.0).to(tl.float32)
            s2 = tl.sum(a2 * q, 0)
            m = tl.maximum(m, s2)
        if K > 3:
            a3 = tl.load(A3 + off, mask, other=0.0).to(tl.float32)
            s3 = tl.sum(a3 * q, 0)
            m = tl.maximum(m, s3)
        if K > 4:
            a4 = tl.load(A4 + off, mask, other=0.0).to(tl.float32)
            s4 = tl.sum(a4 * q, 0)
            m = tl.maximum(m, s4)

        e_null = tl.exp(null_logit - m)
        e0 = tl.exp(s0 - m)
        denom = e_null + e0
        if K > 1:
            e1 = tl.exp(s1 - m)
            denom += e1
        if K > 2:
            e2 = tl.exp(s2 - m)
            denom += e2
        if K > 3:
            e3 = tl.exp(s3 - m)
            denom += e3
        if K > 4:
            e4 = tl.exp(s4 - m)
            denom += e4

        inv_denom = 1.0 / denom
        w_null = e_null * inv_denom
        w0 = e0 * inv_denom
        read = w0 * a0
        w_off = i * (K + 1)
        tl.store(W + w_off, w_null)
        tl.store(W + w_off + 1, w0)
        if K > 1:
            w1 = e1 * inv_denom
            read += w1 * a1
            tl.store(W + w_off + 2, w1)
        if K > 2:
            w2 = e2 * inv_denom
            read += w2 * a2
            tl.store(W + w_off + 3, w2)
        if K > 3:
            w3 = e3 * inv_denom
            read += w3 * a3
            tl.store(W + w_off + 4, w3)
        if K > 4:
            w4 = e4 * inv_denom
            read += w4 * a4
            tl.store(W + w_off + 5, w4)
        tl.store(Scale + i, scale)
        tl.store(Y + off, h * w_null + scale * read, mask)

    @triton.jit
    def _depth_route_bwd(
        H, Q, A0, A1, A2, A3, A4, W, Scale, DY,
        DH, DA0, DA1, DA2, DA3, DA4, PartQ, PartId,
        N, D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, BM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        start = pid * BM
        end = tl.minimum(start + BM, N)
        j = tl.arange(0, BLOCK)
        mask = j < D
        q = tl.load(Q + j, mask, other=0.0).to(tl.float32)
        acc_dq = tl.full((BLOCK,), 0.0, tl.float32)
        acc_did = tl.full((1,), 0.0, tl.float32)
        for i in range(start, end):
            off = i * D + j
            h = tl.load(H + off, mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + off, mask, other=0.0).to(tl.float32)
            scale = tl.load(Scale + i).to(tl.float32)
            w_off = i * (K + 1)
            w_null = tl.load(W + w_off).to(tl.float32)
            w0 = tl.load(W + w_off + 1).to(tl.float32)
            d_read = dy * scale
            a0 = tl.load(A0 + off, mask, other=0.0).to(tl.float32)
            read = w0 * a0
            dw_null = tl.sum(dy * h, 0)
            dw0 = tl.sum(d_read * a0, 0)
            dot_w = w_null * dw_null + w0 * dw0
            if K > 1:
                w1 = tl.load(W + w_off + 2).to(tl.float32)
                a1 = tl.load(A1 + off, mask, other=0.0).to(tl.float32)
                read += w1 * a1
                dw1 = tl.sum(d_read * a1, 0)
                dot_w += w1 * dw1
            if K > 2:
                w2 = tl.load(W + w_off + 3).to(tl.float32)
                a2 = tl.load(A2 + off, mask, other=0.0).to(tl.float32)
                read += w2 * a2
                dw2 = tl.sum(d_read * a2, 0)
                dot_w += w2 * dw2
            if K > 3:
                w3 = tl.load(W + w_off + 4).to(tl.float32)
                a3 = tl.load(A3 + off, mask, other=0.0).to(tl.float32)
                read += w3 * a3
                dw3 = tl.sum(d_read * a3, 0)
                dot_w += w3 * dw3
            if K > 4:
                w4 = tl.load(W + w_off + 5).to(tl.float32)
                a4 = tl.load(A4 + off, mask, other=0.0).to(tl.float32)
                read += w4 * a4
                dw4 = tl.sum(d_read * a4, 0)
                dot_w += w4 * dw4

            d_scale = tl.sum(dy * read, 0)
            tl.store(DH + off, dy * w_null + (d_scale / (D * scale)) * h, mask)
            acc_did += w_null * (dw_null - dot_w)

            ds0 = w0 * (dw0 - dot_w)
            acc_dq += ds0 * a0
            tl.store(DA0 + off, w0 * d_read + ds0 * q, mask)
            if K > 1:
                ds1 = w1 * (dw1 - dot_w)
                acc_dq += ds1 * a1
                tl.store(DA1 + off, w1 * d_read + ds1 * q, mask)
            if K > 2:
                ds2 = w2 * (dw2 - dot_w)
                acc_dq += ds2 * a2
                tl.store(DA2 + off, w2 * d_read + ds2 * q, mask)
            if K > 3:
                ds3 = w3 * (dw3 - dot_w)
                acc_dq += ds3 * a3
                tl.store(DA3 + off, w3 * d_read + ds3 * q, mask)
            if K > 4:
                ds4 = w4 * (dw4 - dot_w)
                acc_dq += ds4 * a4
                tl.store(DA4 + off, w4 * d_read + ds4 * q, mask)
        tl.store(PartQ + pid * D + j, acc_dq, mask)
        tl.store(PartId + pid + tl.arange(0, 1), acc_did)

    @triton.jit
    def _transpose_cast_bf16(Src, Dst, E, R, C, BM: tl.constexpr, BN: tl.constexpr):
        e = tl.program_id(2)
        r = tl.program_id(0) * BM + tl.arange(0, BM)
        c = tl.program_id(1) * BN + tl.arange(0, BN)
        mask_r = r < R
        mask_c = c < C
        base = e * (R * C)
        tile = tl.load(Src + base + r[:, None] * C + c[None, :],
                       mask_r[:, None] & mask_c[None, :], other=0.0)
        tl.store(Dst + base + c[:, None] * R + r[None, :],
                 tl.trans(tile).to(tl.bfloat16), mask_c[:, None] & mask_r[None, :])

    @triton.jit
    def _hc_write_fwd(X, P, W0, W1, Delta, Y, N, D: tl.constexpr,
                      BLOCK: tl.constexpr, BM: tl.constexpr):
        start = tl.program_id(0) * BM
        end = tl.minimum(start + BM, N)
        j = tl.arange(0, BLOCK)
        mask = j < D
        for i in range(start, end):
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
                      N, D: tl.constexpr, BLOCK: tl.constexpr, BM: tl.constexpr,
                      BF16_DELTA: tl.constexpr):
        start = tl.program_id(0) * BM
        end = tl.minimum(start + BM, N)
        j = tl.arange(0, BLOCK)
        mask = j < D
        for i in range(start, end):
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
    def _canon_fwd(X, W, Rel, Y, M, T: tl.constexpr, D: tl.constexpr,
                   BM: tl.constexpr, BD: tl.constexpr):
        i = tl.program_id(0) * BM + tl.arange(0, BM)
        j = tl.program_id(1) * BD + tl.arange(0, BD)
        rel = tl.load(Rel + i, i < M, other=0)
        offset = i[:, None] * D + j[None, :]
        mask_j = j < D
        mod_t = i % T
        acc = tl.full((BM, BD), 0.0, tl.float32)
        for k in tl.static_range(4):
            keep = (i < M) & (mod_t >= k)
            if k > 0:
                keep = keep & (rel >= k)
            v = tl.load(X + offset - k * D, keep[:, None] & mask_j[None, :],
                        other=0.0).to(tl.float32)
            w = tl.load(W + k * D + j, mask_j, other=0.0).to(tl.float32)
            acc += v * w[None, :]
        tl.store(Y + offset, acc, (i[:, None] < M) & mask_j[None, :])

    @triton.jit
    def _canon_bwd(X, W, Rel, DY, DX, Part, M, T: tl.constexpr,
                   D: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
        i = tl.program_id(0) * BM + tl.arange(0, BM)
        j = tl.program_id(1) * BD + tl.arange(0, BD)
        offset = i[:, None] * D + j[None, :]
        mask_j = j < D
        mask = (i[:, None] < M) & mask_j[None, :]
        x = tl.load(X + offset, mask, other=0.0).to(tl.float32)
        mod_t = i % T
        dx = tl.full((BM, BD), 0.0, tl.float32)
        for k in tl.static_range(4):
            keep = (i < M) & (mod_t + k < T)
            rel = tl.load(Rel + i + k, keep, other=0)
            valid = keep
            if k > 0:
                valid = keep & (rel >= k)
            g = tl.load(DY + offset + k * D, valid[:, None] & mask_j[None, :],
                        other=0.0).to(tl.float32)
            w = tl.load(W + k * D + j, mask_j, other=0.0).to(tl.float32)
            dx += g * w[None, :]
            dw = tl.sum(x * g, 0)
            tl.store(Part + (tl.program_id(0) * 4 + k) * D + j, dw, mask_j)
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


def _hc_read_rms_fwd_impl(x, proj_weight, rms_weight, eps, bf16_proj, out_bf16):
    d = x.size(-1)
    n = x.numel() // (2 * d)
    lead = x.shape[:-2]
    y_dtype = torch.bfloat16 if out_bf16 else x.dtype
    if HAS_TRITON and x.is_cuda and d <= 4096 and n > 0:
        y = x.new_empty((*lead, d), dtype=y_dtype)
        p = x.new_empty((*lead, 1), dtype=torch.float32)
        a = x.new_empty((*lead, 1), dtype=torch.float32)
        w0 = x.new_empty((*lead, 1), dtype=torch.float32)
        w1 = x.new_empty((*lead, 1), dtype=torch.float32)
        inv_hc = x.new_empty((n,), dtype=torch.float32)
        inv_rms = x.new_empty((n,), dtype=torch.float32)
        block = triton.next_power_of_2(d)
        _hc_read_rms_fwd[(n,)](
            x, proj_weight, rms_weight, y, p, a, w0, w1, inv_hc, inv_rms,
            d, block, eps, bf16_proj, num_warps=1,
        )
        return y, p, w0, w1, a, inv_hc, inv_rms
    flat = x.flatten(-2)
    inv_hc_col = torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
    z = flat * inv_hc_col
    if bf16_proj:
        logits = F.linear(z.to(torch.bfloat16), proj_weight.to(torch.bfloat16)).float()
    else:
        logits = F.linear(z, proj_weight).float()
    mix, read, r0, r1 = logits.split(1, -1)
    p = (mix + 3.0).sigmoid()
    a = read.sigmoid()
    w0 = 2.0 * (r0 + 0.2).sigmoid()
    w1 = 2.0 * (r1 - 0.2).sigmoid()
    x0, x1 = x.unbind(-2)
    h = a * x0 + (1.0 - a) * x1
    inv_rms_col = torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
    y = ((h * inv_rms_col) * rms_weight).to(y_dtype)
    return (
        y, p.contiguous(), w0.contiguous(), w1.contiguous(), a.contiguous(),
        inv_hc_col.reshape(n).contiguous(), inv_rms_col.reshape(n).contiguous(),
    )


def _hc_read_rms_bwd_impl(x, proj_weight, rms_weight, p, a, w0, w1, inv_hc, inv_rms,
                          dy, dp, dw0, dw1, bf16_proj):
    d = x.size(-1)
    n = inv_hc.numel()
    if n == 0:
        return torch.empty_like(x), torch.zeros_like(proj_weight), torch.zeros_like(rms_weight)
    if HAS_TRITON and x.is_cuda and d <= 4096:
        dx = torch.empty_like(x)
        dl = x.new_empty((4, n), dtype=torch.float32)
        block = triton.next_power_of_2(d)
        bm = 16
        grid_m = triton.cdiv(n, bm)
        part_rw = x.new_empty((grid_m, d), dtype=torch.float32)
        _hc_read_rms_bwd[(grid_m,)](
            x, proj_weight, rms_weight, p, a, w0, w1, inv_hc, inv_rms,
            dy, dp, dw0, dw1, dx, dl, part_rw, n, d,
            block, bm, bf16_proj, num_warps=1,
        )
        d_rms_w = part_rw.sum(0)
        part_w = x.new_empty((triton.cdiv(n, 64), 4, 2 * d), dtype=torch.float32)
        _hc_proj_grad[(part_w.size(0), triton.cdiv(2 * d, 64))](
            x, inv_hc, dl, part_w, n, 2 * d, 64, 64, bf16_proj
        )
        d_proj_w = part_w.sum(0)
        if bf16_proj:
            d_proj_w = d_proj_w.bfloat16().float()
        return dx, d_proj_w, d_rms_w
    inv_hc_col = inv_hc.view(*x.shape[:-2], 1)
    inv_rms_col = inv_rms.view(*x.shape[:-2], 1)
    x0, x1 = x.unbind(-2)
    h = a * x0 + (1.0 - a) * x1
    h_hat = h * inv_rms_col
    dy_f = dy.float()
    d_rms_w = (dy_f * h_hat).reshape(-1, d).sum(0).to(rms_weight.dtype)
    d_h_hat = dy_f * rms_weight.float()
    dot_rms = (h_hat * d_h_hat).mean(-1, keepdim=True)
    dh = inv_rms_col * (d_h_hat - h_hat * dot_rms)
    da = (dh * (x0 - x1)).sum(-1, True)
    sigmoid_grad = torch.ops.aten.sigmoid_backward.default
    dl = torch.cat((sigmoid_grad(dp, p), sigmoid_grad(da, a),
                    sigmoid_grad(2.0 * dw0, 0.5 * w0),
                    sigmoid_grad(2.0 * dw1, 0.5 * w1)), -1)
    with torch.autocast(x.device.type, enabled=False):
        flat = x.flatten(-2)
        z = flat * inv_hc_col
        dtype = torch.bfloat16 if bf16_proj else x.dtype
        dl_c = dl.to(dtype)
        dz = (dl_c @ proj_weight.to(dtype)).float()
        d_proj_w = (dl_c.reshape(-1, 4).T @ z.to(dtype).reshape(-1, 2 * d)).float()
        dinv = (dz * flat).sum(-1, keepdim=True)
        dx = dz * inv_hc_col + (-0.5 * dinv * inv_hc_col.pow(3) / (2 * d)) * (2.0 * flat)
    return dx.view_as(x) + torch.stack((dh * a, dh * (1.0 - a)), -2), d_proj_w, d_rms_w


def _hc_write_read_rms_fwd_impl(x, p0, w00, w01, delta0, hc1_w, rms1_w, eps, bf16_proj, out_bf16):
    d = x.size(-1)
    n = p0.numel()
    lead = x.shape[:-2]
    y_dtype = torch.bfloat16 if out_bf16 else x.dtype
    if HAS_TRITON and x.is_cuda and d <= 4096 and n > 0:
        x_mid = torch.empty_like(x)
        post_h = x.new_empty((*lead, d), dtype=y_dtype)
        p1 = x.new_empty((*lead, 1), dtype=torch.float32)
        a1 = x.new_empty((*lead, 1), dtype=torch.float32)
        w10 = x.new_empty((*lead, 1), dtype=torch.float32)
        w11 = x.new_empty((*lead, 1), dtype=torch.float32)
        inv_hc1 = x.new_empty((n,), dtype=torch.float32)
        inv_rms1 = x.new_empty((n,), dtype=torch.float32)
        block = triton.next_power_of_2(d)
        _hc_write_read_rms_fwd[(n,)](
            x, p0, w00, w01, delta0, hc1_w, rms1_w,
            x_mid, post_h, p1, a1, w10, w11, inv_hc1, inv_rms1,
            d, block, eps, bf16_proj, num_warps=1,
        )
        return x_mid, post_h, p1, w10, w11, a1, inv_hc1, inv_rms1
    x_mid = _hc_write_fwd_impl(x, p0, w00, w01, delta0)
    post_h, p1, w10, w11, a1, inv_hc1, inv_rms1 = _hc_read_rms_fwd_impl(
        x_mid, hc1_w, rms1_w, eps, bf16_proj, out_bf16
    )
    return x_mid, post_h, p1, w10, w11, a1, inv_hc1, inv_rms1


def _hc_write_read_rms_bwd_impl(
    x, p0, w00, w01, delta0, hc1_w, rms1_w, x_mid, p1, a1, w10, w11, inv_hc1, inv_rms1,
    dy_x_mid, dy_post_h, dp1, dw10, dw11, bf16_proj,
):
    d = x.size(-1)
    n = inv_hc1.numel()
    if n == 0:
        return (
            torch.empty_like(x), torch.empty_like(p0), torch.empty_like(w00),
            torch.empty_like(w01), torch.empty_like(delta0),
            torch.zeros_like(hc1_w), torch.zeros_like(rms1_w),
        )
    if HAS_TRITON and x.is_cuda and d <= 4096:
        dx = torch.empty_like(x)
        dp0 = torch.empty_like(p0)
        dw00 = torch.empty_like(w00)
        dw01 = torch.empty_like(w01)
        d_delta0 = torch.empty_like(delta0)
        dl1 = x.new_empty((4, n), dtype=torch.float32)
        block = triton.next_power_of_2(d)
        bm = 16
        grid_m = triton.cdiv(n, bm)
        part_rw1 = x.new_empty((grid_m, d), dtype=torch.float32)
        _hc_write_read_rms_bwd[(grid_m,)](
            x, p0, w00, w01, delta0, hc1_w, rms1_w,
            p1, a1, w10, w11, inv_hc1, inv_rms1,
            dy_x_mid, dy_post_h, dp1, dw10, dw11,
            dx, dp0, dw00, dw01, d_delta0, dl1, part_rw1,
            n, d, block, bm, bf16_proj, delta0.dtype == torch.bfloat16, num_warps=1,
        )
        d_rms1_w = part_rw1.sum(0)
        part_w1 = x.new_empty((triton.cdiv(n, 64), 4, 2 * d), dtype=torch.float32)
        _hc_proj_grad[(part_w1.size(0), triton.cdiv(2 * d, 64))](
            x_mid, inv_hc1, dl1, part_w1, n, 2 * d, 64, 64, bf16_proj
        )
        d_hc1_w = part_w1.sum(0)
        if bf16_proj:
            d_hc1_w = d_hc1_w.bfloat16().float()
        return dx, dp0, dw00, dw01, d_delta0, d_hc1_w, d_rms1_w
    dx_mid_r, d_hc1_w, d_rms1_w = _hc_read_rms_bwd_impl(
        x_mid, hc1_w, rms1_w, p1, a1, w10, w11, inv_hc1, inv_rms1,
        dy_post_h, dp1, dw10, dw11, bf16_proj,
    )
    dx, dp0, dw00, dw01, d_delta0 = _hc_write_bwd_impl(
        x, p0, w00, w01, delta0, (dy_x_mid + dx_mid_r).contiguous(),
    )
    return dx, dp0, dw00, dw01, d_delta0, d_hc1_w, d_rms1_w


def _depth_route_fwd_impl(h, q, id_logit, k, a0, a1, a2, a3, a4, eps):
    d = h.size(-1)
    n = h.numel() // d
    lead = h.shape[:-1]
    if n == 0:
        return (
            h.new_empty(h.shape, dtype=torch.float32),
            h.new_empty((0, k + 1), dtype=torch.float32),
            h.new_empty((0,), dtype=torch.float32),
        )
    if HAS_TRITON and h.is_cuda and d <= 4096:
        y = h.new_empty(h.shape, dtype=torch.float32)
        w = h.new_empty((n, k + 1), dtype=torch.float32)
        scale = h.new_empty((n,), dtype=torch.float32)
        block = triton.next_power_of_2(d)
        _depth_route_fwd[(n,)](
            h, q, id_logit, a0, a1, a2, a3, a4, y, w, scale,
            d, k, block, float(eps), float(math.log(k)), num_warps=1,
        )
        return y, w, scale
    ancs = (a0, a1, a2, a3, a4)[:k]
    stacked = torch.stack(ancs, -2).float()
    hf = h.float()
    qf = q.float()
    score = F.linear(stacked, qf[None]).squeeze(-1)
    null = (id_logit.float().reshape(()) + math.log(k)).expand(*lead, 1)
    weight = torch.cat((null, score), -1).softmax(-1)
    read = (weight[..., 1:, None] * stacked).sum(-2)
    scale = (hf.square().mean(-1, keepdim=True) + eps).sqrt()
    y = hf * weight[..., :1] + scale * read
    return y.to(torch.float32), weight.reshape(n, k + 1).contiguous(), scale.reshape(n).contiguous()


def _depth_route_bwd_impl(h, q, id_logit, k, a0, a1, a2, a3, a4, w, scale, dy):
    d = h.size(-1)
    n = scale.numel()
    lead = h.shape[:-1]
    if n == 0:
        return (
            torch.empty_like(h),
            torch.zeros_like(q),
            torch.zeros_like(id_logit),
            torch.empty_like(a0),
            torch.empty_like(a1) if k > 1 else h.new_empty((0,)),
            torch.empty_like(a2) if k > 2 else h.new_empty((0,)),
            torch.empty_like(a3) if k > 3 else h.new_empty((0,)),
            torch.empty_like(a4) if k > 4 else h.new_empty((0,)),
        )
    if HAS_TRITON and h.is_cuda and d <= 4096:
        dh = torch.empty_like(h)
        da0 = torch.empty_like(a0)
        da1 = torch.empty_like(a1) if k > 1 else h.new_empty((0,))
        da2 = torch.empty_like(a2) if k > 2 else h.new_empty((0,))
        da3 = torch.empty_like(a3) if k > 3 else h.new_empty((0,))
        da4 = torch.empty_like(a4) if k > 4 else h.new_empty((0,))
        block = triton.next_power_of_2(d)
        bm = 8
        grid_m = triton.cdiv(n, bm)
        part_q = h.new_empty((grid_m, d), dtype=torch.float32)
        part_id = h.new_empty((grid_m,), dtype=torch.float32)
        _depth_route_bwd[(grid_m,)](
            h, q, a0, a1, a2, a3, a4, w, scale, dy,
            dh, da0,
            da1 if k > 1 else da0,
            da2 if k > 2 else da0,
            da3 if k > 3 else da0,
            da4 if k > 4 else da0,
            part_q, part_id, n, d, k, block, bm, num_warps=1,
        )
        d_q = part_q.sum(0).to(q.dtype)
        d_id = part_id.sum(0).reshape(id_logit.shape).to(id_logit.dtype)
        return dh, d_q, d_id, da0, da1, da2, da3, da4
    ancs = (a0, a1, a2, a3, a4)[:k]
    hf = h.float()
    dyf = dy.float()
    qf = q.float()
    wf = w.view(*lead, k + 1)
    sf = scale.view(*lead, 1)
    w_null = wf[..., :1]
    read = torch.zeros_like(hf)
    for idx, ak in enumerate(ancs):
        read = read + wf[..., idx + 1:idx + 2] * ak.float()
    d_read = dyf * sf
    d_scale = (dyf * read).sum(-1, keepdim=True)
    dh = dyf * w_null + (d_scale / (d * sf)) * hf
    dw_null = (dyf * hf).sum(-1, keepdim=True)
    dw_list = [(d_read * ak.float()).sum(-1, keepdim=True) for ak in ancs]
    dot_w = w_null * dw_null
    for idx, dwk in enumerate(dw_list):
        dot_w = dot_w + wf[..., idx + 1:idx + 2] * dwk
    d_null = w_null * (dw_null - dot_w)
    d_id = d_null.sum().reshape(id_logit.shape).to(id_logit.dtype)
    d_q = torch.zeros_like(qf)
    das = []
    for idx, ak in enumerate(ancs):
        wk = wf[..., idx + 1:idx + 2]
        dsk = wk * (dw_list[idx] - dot_w)
        d_q = d_q + (dsk * ak.float()).reshape(-1, d).sum(0)
        das.append((wk * d_read + dsk * qf).to(ak.dtype))
    while len(das) < 5:
        das.append(h.new_empty((0,)))
    return dh.to(h.dtype), d_q.to(q.dtype), d_id, das[0], das[1], das[2], das[3], das[4]


def _hc_write_fwd_impl(x, p, w0, w1, delta):
    d = x.size(-1)
    n = p.numel()
    if HAS_TRITON and x.is_cuda and d <= 4096 and n > 0:
        y = torch.empty_like(x)
        block = triton.next_power_of_2(d)
        bm = 8
        _hc_write_fwd[(triton.cdiv(n, bm),)](
            x, p, w0, w1, delta, y, n, d, block, bm, num_warps=2,
        )
        return y
    x0, x1 = x.unbind(-2)
    q = 1.0 - p
    return torch.stack((p * x0 + q * x1 + w0 * delta, q * x0 + p * x1 + w1 * delta), -2).to(x.dtype)


def _hc_write_bwd_impl(x, p, w0, w1, delta, dy):
    d = x.size(-1)
    n = p.numel()
    if HAS_TRITON and x.is_cuda and d <= 4096 and n > 0:
        dx, dp, dw0, dw1, dd = (torch.empty_like(t) for t in (x, p, w0, w1, delta))
        block = triton.next_power_of_2(d)
        bm = 8
        _hc_write_bwd[(triton.cdiv(n, bm),)](
            x, p, w0, w1, delta, dy, dx, dp, dw0, dw1, dd, n, d,
            block, bm, delta.dtype == torch.bfloat16, num_warps=2,
        )
        return dx, dp, dw0, dw1, dd
    x0, x1 = x.unbind(-2)
    g0, g1 = dy.unbind(-2)
    q = 1.0 - p
    dx = torch.stack((g0 * p + g1 * q, g0 * q + g1 * p), -2).to(x.dtype)
    dp = (((g1 * x1).sum(-1, True) + (g0 * x0).sum(-1, True))
          - ((g1 * x0).sum(-1, True) + (g0 * x1).sum(-1, True)))
    dd = (g0 * w0).to(delta.dtype) + (g1 * w1).to(delta.dtype)
    return dx, dp, (g0 * delta).sum(-1, True), (g1 * delta).sum(-1, True), dd


def _canon_fwd_impl(x, weight, rel):
    m, t, d = rel.numel(), x.size(1), x.size(2)
    if HAS_TRITON and x.is_cuda and m > 0:
        y = torch.empty_like(x)
        _canon_fwd[(triton.cdiv(m, 64), triton.cdiv(d, 128))](
            x, weight, rel, y, m, t, d, 64, 128, num_warps=8,
        )
        return y
    hist = F.pad(x, (0, 0, 3, 0))
    y = x * weight[0]
    for k in range(1, 4):
        y = y + torch.where(rel[..., None] >= k, hist[:, 3-k:3-k+t], 0.0) * weight[k]
    return y.to(x.dtype)


def _canon_bwd_impl(x, weight, rel, dy):
    m, t, d = rel.numel(), x.size(1), x.size(2)
    if HAS_TRITON and x.is_cuda and m > 0:
        dx = torch.empty_like(x)
        part = x.new_empty((triton.cdiv(m, 64), 4, d), dtype=torch.float32)
        _canon_bwd[(part.size(0), triton.cdiv(d, 64))](
            x, weight, rel, dy, dx, part, m, t, d, 64, 64, num_warps=4,
        )
        return dx, part.sum(0).to(weight.dtype)
    dx = dy * weight[0]
    dw = [(dy * x).sum((0, 1))]
    for k in range(1, 4):
        valid = rel[..., None] >= k
        src = F.pad(x, (0, 0, k, 0))[:, :t]
        dw.append((dy * torch.where(valid, src, 0.0)).sum((0, 1)))
        g = torch.where(valid, dy * weight[k], 0.0)
        dx = dx + F.pad(g, (0, 0, 0, k))[:, k:]
    return dx.to(x.dtype), torch.stack(dw).to(weight.dtype)


def triton_transpose_cast_bf16(src, dst=None):
    """Coalesced 2D-tiled [E, R, C] -> [E, C, R] BF16 transpose-cast."""
    if src.ndim != 3:
        raise ValueError("Expected 3D tensor [E, R, C]")
    e, r, c = src.shape
    if dst is None:
        dst = torch.empty((e, c, r), dtype=torch.bfloat16, device=src.device)
    elif dst.shape != (e, c, r) or dst.dtype != torch.bfloat16 or not dst.is_contiguous():
        raise ValueError("Invalid destination buffer for BF16 transpose-cast")
    if e == 0 or r == 0 or c == 0:
        return dst
    if HAS_TRITON and src.is_cuda and src.is_contiguous():
        _transpose_cast_bf16[(triton.cdiv(r, 32), triton.cdiv(c, 32), e)](
            src, dst, e, r, c, 32, 32, num_warps=4,
        )
        return dst
    dst.copy_(src.transpose(1, 2))
    return dst


class _ReadHCRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, proj_weight, rms_weight, eps, bf16_proj, out_bf16):
        y, p, w0, w1, a, inv_hc, inv_rms = _hc_read_rms_fwd_impl(
            x, proj_weight, rms_weight, eps, bf16_proj, out_bf16
        )
        ctx.save_for_backward(x, proj_weight, rms_weight, p, a, w0, w1, inv_hc, inv_rms)
        ctx.bf16_proj = bf16_proj
        ctx.out_bf16 = out_bf16
        return y, p, w0, w1

    @staticmethod
    def backward(ctx, dy, dp, dw0, dw1):
        x, proj_weight, rms_weight, p, a, w0, w1, inv_hc, inv_rms = ctx.saved_tensors
        if dy is None:
            dy = x.new_zeros((*x.shape[:-2], x.size(-1)),
                             dtype=torch.bfloat16 if ctx.out_bf16 else x.dtype)
        if dp is None:
            dp = torch.zeros_like(p)
        if dw0 is None:
            dw0 = torch.zeros_like(w0)
        if dw1 is None:
            dw1 = torch.zeros_like(w1)
        dx, d_proj_w, d_rms_w = _hc_read_rms_bwd_impl(
            x, proj_weight, rms_weight, p, a, w0, w1, inv_hc, inv_rms,
            dy.contiguous(), dp.contiguous(), dw0.contiguous(), dw1.contiguous(),
            ctx.bf16_proj,
        )
        return dx, d_proj_w, d_rms_w, None, None, None


class _WriteReadHCRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p0, w00, w01, delta0, hc1_w, rms1_w, eps, bf16_proj, out_bf16):
        x_mid, post_h, p1, w10, w11, a1, inv_hc1, inv_rms1 = _hc_write_read_rms_fwd_impl(
            x, p0, w00, w01, delta0, hc1_w, rms1_w, eps, bf16_proj, out_bf16
        )
        ctx.save_for_backward(
            x, p0, w00, w01, delta0, hc1_w, rms1_w, x_mid, p1, a1, w10, w11, inv_hc1, inv_rms1
        )
        ctx.bf16_proj = bf16_proj
        ctx.out_bf16 = out_bf16
        return x_mid, post_h, p1, w10, w11

    @staticmethod
    def backward(ctx, dy_x_mid, dy_post_h, dp1, dw10, dw11):
        (x, p0, w00, w01, delta0, hc1_w, rms1_w,
         x_mid, p1, a1, w10, w11, inv_hc1, inv_rms1) = ctx.saved_tensors
        if dy_x_mid is None:
            dy_x_mid = torch.zeros_like(x)
        if dy_post_h is None:
            dy_post_h = x.new_zeros((*x.shape[:-2], x.size(-1)),
                                    dtype=torch.bfloat16 if ctx.out_bf16 else x.dtype)
        if dp1 is None:
            dp1 = torch.zeros_like(p1)
        if dw10 is None:
            dw10 = torch.zeros_like(w10)
        if dw11 is None:
            dw11 = torch.zeros_like(w11)
        dx, dp0, dw00, dw01, d_delta0, d_hc1_w, d_rms1_w = _hc_write_read_rms_bwd_impl(
            x, p0, w00, w01, delta0, hc1_w, rms1_w, x_mid, p1, a1, w10, w11, inv_hc1, inv_rms1,
            dy_x_mid.contiguous(), dy_post_h.contiguous(),
            dp1.contiguous(), dw10.contiguous(), dw11.contiguous(), ctx.bf16_proj,
        )
        return dx, dp0, dw00, dw01, d_delta0, d_hc1_w, d_rms1_w, None, None, None


class _DepthRouteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, q, id_logit, k, a0, a1, a2, a3, a4, eps):
        y, w, scale = _depth_route_fwd_impl(h, q, id_logit, k, a0, a1, a2, a3, a4, eps)
        ctx.k = k
        ctx.save_for_backward(h, q, id_logit, w, scale, a0, a1, a2, a3, a4)
        return y

    @staticmethod
    def backward(ctx, dy):
        h, q, id_logit, w, scale, a0, a1, a2, a3, a4 = ctx.saved_tensors
        if dy is None:
            dy = torch.zeros_like(h)
        k = ctx.k
        dh, dq, did, da0, da1, da2, da3, da4 = _depth_route_bwd_impl(
            h, q, id_logit, k, a0, a1, a2, a3, a4, w, scale, dy.contiguous(),
        )
        return (
            dh, dq, did, None,
            da0,
            da1 if k > 1 else None,
            da2 if k > 2 else None,
            da3 if k > 3 else None,
            da4 if k > 4 else None,
            None,
        )


class _WriteHC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, w0, w1, delta):
        ctx.save_for_backward(x, p, w0, w1, delta)
        return _hc_write_fwd_impl(x, p, w0, w1, delta)

    @staticmethod
    def backward(ctx, dy):
        x, p, w0, w1, delta = ctx.saved_tensors
        return _hc_write_bwd_impl(x, p, w0, w1, delta, dy.contiguous())


class _Canon(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, rel):
        ctx.save_for_backward(x, weight, rel)
        return _canon_fwd_impl(x, weight, rel)

    @staticmethod
    def backward(ctx, dy):
        x, weight, rel = ctx.saved_tensors
        dx, dw = _canon_bwd_impl(x, weight, rel, dy.contiguous())
        return dx, dw, None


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


def triton_hc_read_rms(streams, proj_weight, rms_weight, eps=1e-5, out_bf16=True, *, bf16_proj=None):
    """Fused mHC read + RMSNorm -> BF16/FP32 in registers without writing FP32 h."""
    d = streams.size(-1)
    if streams.size(-2) != 2 or proj_weight.shape != (4, 2 * d) or rms_weight.shape != (d,):
        raise ValueError("invalid two-stream projection or RMSNorm weight")
    if (streams.dtype != torch.float32 or proj_weight.dtype != torch.float32
            or rms_weight.dtype != torch.float32):
        raise TypeError("mHC read+RMSNorm uses FP32 residuals and master weights")
    if bf16_proj is None:
        device = streams.device.type
        bf16_proj = torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) == torch.bfloat16
    if _HAS_CUSTOM_OP:
        y, p, w0, w1, _, _, _ = torch.ops.kora.hc_read_rms_fwd(
            streams.contiguous(), proj_weight.contiguous(), rms_weight.contiguous(),
            float(eps), bool(bf16_proj), bool(out_bf16),
        )
        return y, (p, w0, w1)
    y, p, w0, w1 = _ReadHCRMS.apply(
        streams.contiguous(), proj_weight.contiguous(), rms_weight.contiguous(),
        float(eps), bool(bf16_proj), bool(out_bf16),
    )
    return y, (p, w0, w1)


def triton_hc_write(streams, controls, delta):
    """Apply the symmetric doubly stochastic transition and branch increment."""
    p, w0, w1 = controls
    if (streams.size(-2) != 2 or delta.shape != (*streams.shape[:-2], streams.size(-1))
            or any(t.shape != (*streams.shape[:-2], 1) for t in controls)):
        raise ValueError("invalid write shapes")
    if _HAS_CUSTOM_OP:
        return torch.ops.kora.hc_write_fwd(
            streams.contiguous(), p.contiguous(), w0.contiguous(),
            w1.contiguous(), delta.contiguous(),
        )
    return _WriteHC.apply(streams.contiguous(), p.contiguous(), w0.contiguous(),
                          w1.contiguous(), delta.contiguous())


def triton_hc_write_read_rms(streams, controls0, delta0, hc1_w, rms1_w,
                             eps=1e-5, out_bf16=True, *, bf16_proj=None):
    """Fused mHC write + next mHC read + RMSNorm, fusing dx_mid add in registers in backward."""
    p0, w00, w01 = controls0
    d = streams.size(-1)
    lead = streams.shape[:-2]
    if (streams.size(-2) != 2 or delta0.shape != (*lead, d)
            or any(t.shape != (*lead, 1) for t in controls0)
            or hc1_w.shape != (4, 2 * d) or rms1_w.shape != (d,)):
        raise ValueError("invalid fused mHC write+read+RMSNorm shapes")
    if (streams.dtype != torch.float32 or hc1_w.dtype != torch.float32
            or rms1_w.dtype != torch.float32):
        raise TypeError("mHC write+read+RMSNorm uses FP32 residuals and master weights")
    if bf16_proj is None:
        device = streams.device.type
        bf16_proj = torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) == torch.bfloat16
    if _HAS_CUSTOM_OP:
        x_mid, post_h, p1, w10, w11, _, _, _ = torch.ops.kora.hc_write_read_rms_fwd(
            streams.contiguous(), p0.contiguous(), w00.contiguous(), w01.contiguous(),
            delta0.contiguous(), hc1_w.contiguous(), rms1_w.contiguous(),
            float(eps), bool(bf16_proj), bool(out_bf16),
        )
        return x_mid, post_h, (p1, w10, w11)
    x_mid, post_h, p1, w10, w11 = _WriteReadHCRMS.apply(
        streams.contiguous(), p0.contiguous(), w00.contiguous(), w01.contiguous(),
        delta0.contiguous(), hc1_w.contiguous(), rms1_w.contiguous(),
        float(eps), bool(bf16_proj), bool(out_bf16),
    )
    return x_mid, post_h, (p1, w10, w11)


def triton_depth_route(h, anchors, query, identity_logit, eps=1e-5):
    """Fused DepthRoute over 1..5 anchor tensors without stacking anchor_bank."""
    k = len(anchors)
    if not 1 <= k <= 5:
        raise ValueError("triton_depth_route supports 1..5 anchors")
    d = h.size(-1)
    if query.shape != (d,) or identity_logit.numel() != 1:
        raise ValueError("invalid DepthRoute query or identity_logit shape")
    if any(a.shape != h.shape for a in anchors):
        raise ValueError("anchor shape mismatch in triton_depth_route")
    a0 = anchors[0].contiguous()
    a1 = anchors[1].contiguous() if k > 1 else a0
    a2 = anchors[2].contiguous() if k > 2 else a0
    a3 = anchors[3].contiguous() if k > 3 else a0
    a4 = anchors[4].contiguous() if k > 4 else a0
    if _HAS_CUSTOM_OP:
        y, _, _ = torch.ops.kora.depth_route_fwd(
            h.contiguous(), query.contiguous(), identity_logit.contiguous(),
            k, a0, a1, a2, a3, a4, float(eps),
        )
        return y
    return _DepthRouteFn.apply(
        h.contiguous(), query.contiguous(), identity_logit.contiguous(),
        k, a0, a1, a2, a3, a4, float(eps),
    )


def triton_canon_conv(x, weight, rel):
    """Apply four causal depthwise taps, in lag order, without crossing BOS."""
    if x.ndim != 3 or rel.shape != x.shape[:-1] or weight.shape != (4, x.size(-1)):
        raise ValueError("expected [B,T,D], [4,D], [B,T]")
    if _HAS_CUSTOM_OP:
        return torch.ops.kora.canon_conv_fwd(x.contiguous(), weight.contiguous(), rel.contiguous())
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

    @triton.jit
    def _relu_sq_fwd(H, HRelu, Act, N_ELEM, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N_ELEM
        h = tl.load(H + idx, mask, other=0.0).to(tl.float32)
        r = tl.maximum(h, 0.0)
        tl.store(HRelu + idx, r, mask)
        tl.store(Act + idx, r * r, mask)

    @triton.jit
    def _relu_sq_bwd(HRelu, DAct, Act, DH, N_ELEM, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N_ELEM
        r = tl.load(HRelu + idx, mask, other=0.0).to(tl.float32)
        da = tl.load(DAct + idx, mask, other=0.0).to(tl.float32)
        tl.store(Act + idx, r * r, mask)
        tl.store(DH + idx, 2.0 * r * da, mask)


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


_NATIVE_GROUPED_CACHE = {}


def _supports_native_grouped_mm(device):
    if not hasattr(F, "grouped_mm") or device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _NATIVE_GROUPED_CACHE.get(idx)
    if cached is None:
        # Native CUTLASS/cuBLASLt grouped_mm fast path is capture-safe on Hopper (sm_90) and Blackwell B-series (sm_100);
        # sm_120 (RTX PRO 6000) stays on device-side Triton _RaggedLinear to avoid PyTorch D2H fallback.
        cached = torch.cuda.get_device_capability(device)[0] in (9, 10)
        _NATIVE_GROUPED_CACHE[idx] = cached
    return cached


def _grouped_relu2_fwd_impl(rows, counts, up, down, pre_transposed):
    m, k = rows.shape
    e = counts.numel()
    n = up.size(2) if pre_transposed else up.size(1)
    ends = counts.cumsum(0, dtype=torch.int32)
    if m == 0:
        return rows.new_empty((0, k)), rows.new_empty((0, n)), ends
    if HAS_TRITON and rows.is_cuda:
        if _supports_native_grouped_mm(rows.device) and rows.dtype == torch.bfloat16:
            with torch.autocast("cuda", enabled=False):
                r = rows.contiguous()
                dt = r.dtype
                up_arg = up if pre_transposed else up.transpose(1, 2)
                down_arg = down if pre_transposed else down.transpose(1, 2)
                h = F.grouped_mm(r, up_arg, offs=ends, out_dtype=dt)
                h_relu = torch.empty_like(h)
                act = torch.empty_like(h)
                n_elem = h.numel()
                _relu_sq_fwd[(triton.cdiv(n_elem, 1024),)](h, h_relu, act, n_elem, 1024, num_warps=4)
                out = F.grouped_mm(act, down_arg, offs=ends, out_dtype=dt)
                return out, h_relu, ends
        tiles = _tile_ends(counts)
        with torch.autocast("cuda", enabled=False):
            r = rows.contiguous()
            up_nk = up.transpose(1, 2).contiguous() if pre_transposed else up.contiguous()
            down_kn = down.transpose(1, 2).contiguous() if pre_transposed else down.contiguous()
            h = _device_product(r, up_nk, ends, tiles, fp8=False)
            h_relu = torch.empty_like(h)
            act = torch.empty_like(h)
            n_elem = h.numel()
            _relu_sq_fwd[(triton.cdiv(n_elem, 1024),)](h, h_relu, act, n_elem, 1024, num_warps=4)
            out = _device_product(act, down_kn, ends, tiles, fp8=False)
            return out, h_relu, ends
    up_nk = up.transpose(1, 2) if pre_transposed else up
    down_kn = down.transpose(1, 2) if pre_transposed else down
    hs, outs = [], []
    prev = 0
    for i in range(e):
        nxt = int(ends[i])
        if nxt == prev:
            hs.append(rows.new_empty((0, n)))
            outs.append(rows.new_empty((0, k)))
        else:
            hi = F.relu(F.linear(rows[prev:nxt], up_nk[i]))
            hs.append(hi)
            outs.append(F.linear(hi.square(), down_kn[i]))
        prev = nxt
    return torch.cat(outs, 0).to(rows.dtype), torch.cat(hs, 0).to(rows.dtype), ends


def _grouped_relu2_bwd_impl(rows, counts, up, down, h_relu, ends, dout, pre_transposed):
    m, k = rows.shape
    e = counts.numel()
    if m == 0:
        return torch.empty_like(rows), torch.zeros_like(up), torch.zeros_like(down)
    if HAS_TRITON and rows.is_cuda:
        if _supports_native_grouped_mm(rows.device) and rows.dtype == torch.bfloat16:
            with torch.autocast("cuda", enabled=False):
                r = rows.contiguous()
                dy = dout.contiguous()
                dt = r.dtype
                down_bwd = down.transpose(1, 2) if pre_transposed else down
                d_act = F.grouped_mm(dy, down_bwd, offs=ends, out_dtype=dt)
                act = torch.empty_like(h_relu)
                d_h = torch.empty_like(h_relu)
                n_elem = h_relu.numel()
                _relu_sq_bwd[(triton.cdiv(n_elem, 1024),)](h_relu, d_act, act, d_h, n_elem, 1024, num_warps=4)
                d_down_t = F.grouped_mm(act.transpose(0, 1), dy, offs=ends, out_dtype=dt)
                d_down = d_down_t if pre_transposed else d_down_t.transpose(1, 2).contiguous()
                up_bwd = up.transpose(1, 2) if pre_transposed else up
                d_rows = F.grouped_mm(d_h, up_bwd, offs=ends, out_dtype=dt)
                d_up_t = F.grouped_mm(r.transpose(0, 1), d_h, offs=ends, out_dtype=dt)
                d_up = d_up_t if pre_transposed else d_up_t.transpose(1, 2).contiguous()
                return d_rows, d_up, d_down
        tiles = _tile_ends(counts)
        with torch.autocast("cuda", enabled=False):
            r = rows.contiguous()
            dy = dout.contiguous()
            up_nk = up.transpose(1, 2).contiguous() if pre_transposed else up.contiguous()
            down_kn = down.transpose(1, 2).contiguous() if pre_transposed else down.contiguous()
            d_act = _device_product(dy, down_kn, ends, tiles, transpose=True)
            act = torch.empty_like(h_relu)
            d_h = torch.empty_like(h_relu)
            n_elem = h_relu.numel()
            _relu_sq_bwd[(triton.cdiv(n_elem, 1024),)](h_relu, d_act, act, d_h, n_elem, 1024, num_warps=4)
            ed, n_d, k_d = down_kn.shape
            d_down_kn = torch.empty_like(down_kn)
            _group_dw[(triton.cdiv(n_d, 64), triton.cdiv(k_d, 64), ed)](
                act, dy, ends, d_down_kn, k_d, n_d, 64, 64, 64, num_warps=4, num_stages=3
            )
            d_rows, d_up_nk = _device_gradients(r, up_nk, ends, tiles, d_h)
            d_up = d_up_nk.transpose(1, 2).contiguous() if pre_transposed else d_up_nk
            d_down = d_down_kn.transpose(1, 2).contiguous() if pre_transposed else d_down_kn
            return d_rows, d_up, d_down
    up_nk = up.transpose(1, 2) if pre_transposed else up
    down_kn = down.transpose(1, 2) if pre_transposed else down
    d_rows = torch.empty_like(rows)
    d_up_nk = torch.zeros_like(up_nk)
    d_down_kn = torch.zeros_like(down_kn)
    prev = 0
    for i in range(e):
        nxt = int(ends[i])
        if nxt > prev:
            ri = rows[prev:nxt]
            hr = h_relu[prev:nxt]
            dyi = dout[prev:nxt]
            act = hr.square()
            d_act = dyi @ down_kn[i]
            d_down_kn[i] = dyi.T @ act
            d_h = (2.0 * hr.float() * d_act.float()).to(rows.dtype)
            d_rows[prev:nxt] = d_h @ up_nk[i]
            d_up_nk[i] = d_h.T @ ri
        prev = nxt
    d_up = d_up_nk.transpose(1, 2).contiguous() if pre_transposed else d_up_nk
    d_down = d_down_kn.transpose(1, 2).contiguous() if pre_transposed else d_down_kn
    return d_rows.to(rows.dtype), d_up.to(up.dtype), d_down.to(down.dtype)


_HAS_CUSTOM_OP = hasattr(torch, "library") and hasattr(torch.library, "custom_op")

if _HAS_CUSTOM_OP and not hasattr(getattr(torch.ops, "kora", None), "hc_read_rms_fwd"):
    @torch.library.custom_op("kora::hc_read_rms_fwd", mutates_args=())
    def _op_hc_read_rms_fwd(
        x: torch.Tensor,
        proj_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        eps: float,
        bf16_proj: bool,
        out_bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor]:
        return _hc_read_rms_fwd_impl(x, proj_weight, rms_weight, eps, bf16_proj, out_bf16)

    @_op_hc_read_rms_fwd.register_fake
    def _fake_hc_read_rms_fwd(x, proj_weight, rms_weight, eps, bf16_proj, out_bf16):
        d = x.size(-1)
        n = x.numel() // (2 * d)
        lead = x.shape[:-2]
        y_dtype = torch.bfloat16 if out_bf16 else x.dtype
        return (
            x.new_empty((*lead, d), dtype=y_dtype),
            x.new_empty((*lead, 1), dtype=torch.float32),
            x.new_empty((*lead, 1), dtype=torch.float32),
            x.new_empty((*lead, 1), dtype=torch.float32),
            x.new_empty((*lead, 1), dtype=torch.float32),
            x.new_empty((n,), dtype=torch.float32),
            x.new_empty((n,), dtype=torch.float32),
        )

    @torch.library.custom_op("kora::hc_read_rms_bwd", mutates_args=())
    def _op_hc_read_rms_bwd(
        x: torch.Tensor,
        proj_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        p: torch.Tensor,
        a: torch.Tensor,
        w0: torch.Tensor,
        w1: torch.Tensor,
        inv_hc: torch.Tensor,
        inv_rms: torch.Tensor,
        dy: torch.Tensor,
        dp: torch.Tensor,
        dw0: torch.Tensor,
        dw1: torch.Tensor,
        bf16_proj: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _hc_read_rms_bwd_impl(
            x, proj_weight, rms_weight, p, a, w0, w1, inv_hc, inv_rms,
            dy, dp, dw0, dw1, bf16_proj,
        )

    @_op_hc_read_rms_bwd.register_fake
    def _fake_hc_read_rms_bwd(x, proj_weight, rms_weight, p, a, w0, w1, inv_hc, inv_rms,
                              dy, dp, dw0, dw1, bf16_proj):
        return torch.empty_like(x), torch.empty_like(proj_weight), torch.empty_like(rms_weight)

    def _setup_hc_read_rms(ctx, inputs, output):
        x, proj_weight, rms_weight, _eps, bf16_proj, out_bf16 = inputs
        _y, p, w0, w1, a, inv_hc, inv_rms = output
        ctx.save_for_backward(x, proj_weight, rms_weight, p, a, w0, w1, inv_hc, inv_rms)
        ctx.bf16_proj = bf16_proj
        ctx.out_bf16 = out_bf16

    def _bwd_hc_read_rms(ctx, dy, dp, dw0, dw1, _da, _d_inv_hc, _d_inv_rms):
        x, proj_weight, rms_weight, p, a, w0, w1, inv_hc, inv_rms = ctx.saved_tensors
        if dy is None:
            dy = x.new_zeros((*x.shape[:-2], x.size(-1)),
                             dtype=torch.bfloat16 if ctx.out_bf16 else x.dtype)
        if dp is None:
            dp = torch.zeros_like(p)
        if dw0 is None:
            dw0 = torch.zeros_like(w0)
        if dw1 is None:
            dw1 = torch.zeros_like(w1)
        dx, d_proj_w, d_rms_w = torch.ops.kora.hc_read_rms_bwd(
            x, proj_weight, rms_weight, p, a, w0, w1, inv_hc, inv_rms,
            dy.contiguous(), dp.contiguous(), dw0.contiguous(), dw1.contiguous(),
            ctx.bf16_proj,
        )
        return dx, d_proj_w, d_rms_w, None, None, None

    _op_hc_read_rms_fwd.register_autograd(_bwd_hc_read_rms, setup_context=_setup_hc_read_rms)

    @torch.library.custom_op("kora::hc_write_fwd", mutates_args=())
    def _op_hc_write_fwd(
        x: torch.Tensor,
        p: torch.Tensor,
        w0: torch.Tensor,
        w1: torch.Tensor,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        return _hc_write_fwd_impl(x, p, w0, w1, delta)

    @_op_hc_write_fwd.register_fake
    def _fake_hc_write_fwd(x, p, w0, w1, delta):
        return torch.empty_like(x)

    @torch.library.custom_op("kora::hc_write_bwd", mutates_args=())
    def _op_hc_write_bwd(
        x: torch.Tensor,
        p: torch.Tensor,
        w0: torch.Tensor,
        w1: torch.Tensor,
        delta: torch.Tensor,
        dy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _hc_write_bwd_impl(x, p, w0, w1, delta, dy)

    @_op_hc_write_bwd.register_fake
    def _fake_hc_write_bwd(x, p, w0, w1, delta, dy):
        return (
            torch.empty_like(x),
            torch.empty_like(p),
            torch.empty_like(w0),
            torch.empty_like(w1),
            torch.empty_like(delta),
        )

    def _setup_hc_write(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _bwd_hc_write(ctx, dy):
        x, p, w0, w1, delta = ctx.saved_tensors
        if dy is None:
            dy = torch.zeros_like(x)
        return torch.ops.kora.hc_write_bwd(x, p, w0, w1, delta, dy.contiguous())

    _op_hc_write_fwd.register_autograd(_bwd_hc_write, setup_context=_setup_hc_write)

    @torch.library.custom_op("kora::hc_write_read_rms_fwd", mutates_args=())
    def _op_hc_write_read_rms_fwd(
        x: torch.Tensor,
        p0: torch.Tensor,
        w00: torch.Tensor,
        w01: torch.Tensor,
        delta0: torch.Tensor,
        hc1_w: torch.Tensor,
        rms1_w: torch.Tensor,
        eps: float,
        bf16_proj: bool,
        out_bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _hc_write_read_rms_fwd_impl(
            x, p0, w00, w01, delta0, hc1_w, rms1_w, eps, bf16_proj, out_bf16
        )

    @_op_hc_write_read_rms_fwd.register_fake
    def _fake_hc_write_read_rms_fwd(x, p0, w00, w01, delta0, hc1_w, rms1_w, eps, bf16_proj, out_bf16):
        d = x.size(-1)
        n = x.numel() // (2 * d)
        lead = x.shape[:-2]
        y_dtype = torch.bfloat16 if out_bf16 else x.dtype
        return (
            torch.empty_like(x),
            x.new_empty((*lead, d), dtype=y_dtype),
            x.new_empty((*lead, 1), dtype=torch.float32),
            x.new_empty((*lead, 1), dtype=torch.float32),
            x.new_empty((*lead, 1), dtype=torch.float32),
            x.new_empty((*lead, 1), dtype=torch.float32),
            x.new_empty((n,), dtype=torch.float32),
            x.new_empty((n,), dtype=torch.float32),
        )

    @torch.library.custom_op("kora::hc_write_read_rms_bwd", mutates_args=())
    def _op_hc_write_read_rms_bwd(
        x: torch.Tensor,
        p0: torch.Tensor,
        w00: torch.Tensor,
        w01: torch.Tensor,
        delta0: torch.Tensor,
        hc1_w: torch.Tensor,
        rms1_w: torch.Tensor,
        x_mid: torch.Tensor,
        p1: torch.Tensor,
        a1: torch.Tensor,
        w10: torch.Tensor,
        w11: torch.Tensor,
        inv_hc1: torch.Tensor,
        inv_rms1: torch.Tensor,
        dy_x_mid: torch.Tensor,
        dy_post_h: torch.Tensor,
        dp1: torch.Tensor,
        dw10: torch.Tensor,
        dw11: torch.Tensor,
        bf16_proj: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor]:
        return _hc_write_read_rms_bwd_impl(
            x, p0, w00, w01, delta0, hc1_w, rms1_w, x_mid, p1, a1, w10, w11, inv_hc1, inv_rms1,
            dy_x_mid, dy_post_h, dp1, dw10, dw11, bf16_proj,
        )

    @_op_hc_write_read_rms_bwd.register_fake
    def _fake_hc_write_read_rms_bwd(
        x, p0, w00, w01, delta0, hc1_w, rms1_w, x_mid, p1, a1, w10, w11, inv_hc1, inv_rms1,
        dy_x_mid, dy_post_h, dp1, dw10, dw11, bf16_proj,
    ):
        return (
            torch.empty_like(x),
            torch.empty_like(p0),
            torch.empty_like(w00),
            torch.empty_like(w01),
            torch.empty_like(delta0),
            torch.empty_like(hc1_w),
            torch.empty_like(rms1_w),
        )

    def _setup_hc_write_read_rms(ctx, inputs, output):
        x, p0, w00, w01, delta0, hc1_w, rms1_w, _eps, bf16_proj, out_bf16 = inputs
        x_mid, _post_h, p1, w10, w11, a1, inv_hc1, inv_rms1 = output
        ctx.save_for_backward(
            x, p0, w00, w01, delta0, hc1_w, rms1_w, x_mid, p1, a1, w10, w11, inv_hc1, inv_rms1
        )
        ctx.bf16_proj = bf16_proj
        ctx.out_bf16 = out_bf16

    def _bwd_hc_write_read_rms(ctx, dy_x_mid, dy_post_h, dp1, dw10, dw11, _da1, _d_inv_hc1, _d_inv_rms1):
        (x, p0, w00, w01, delta0, hc1_w, rms1_w,
         x_mid, p1, a1, w10, w11, inv_hc1, inv_rms1) = ctx.saved_tensors
        if dy_x_mid is None:
            dy_x_mid = torch.zeros_like(x)
        if dy_post_h is None:
            dy_post_h = x.new_zeros((*x.shape[:-2], x.size(-1)),
                                    dtype=torch.bfloat16 if ctx.out_bf16 else x.dtype)
        if dp1 is None:
            dp1 = torch.zeros_like(p1)
        if dw10 is None:
            dw10 = torch.zeros_like(w10)
        if dw11 is None:
            dw11 = torch.zeros_like(w11)
        dx, dp0, dw00, dw01, d_delta0, d_hc1_w, d_rms1_w = torch.ops.kora.hc_write_read_rms_bwd(
            x, p0, w00, w01, delta0, hc1_w, rms1_w, x_mid, p1, a1, w10, w11, inv_hc1, inv_rms1,
            dy_x_mid.contiguous(), dy_post_h.contiguous(),
            dp1.contiguous(), dw10.contiguous(), dw11.contiguous(), ctx.bf16_proj,
        )
        return dx, dp0, dw00, dw01, d_delta0, d_hc1_w, d_rms1_w, None, None, None

    _op_hc_write_read_rms_fwd.register_autograd(
        _bwd_hc_write_read_rms, setup_context=_setup_hc_write_read_rms
    )

    @torch.library.custom_op("kora::depth_route_fwd", mutates_args=())
    def _op_depth_route_fwd(
        h: torch.Tensor,
        q: torch.Tensor,
        id_logit: torch.Tensor,
        k: int,
        a0: torch.Tensor,
        a1: torch.Tensor,
        a2: torch.Tensor,
        a3: torch.Tensor,
        a4: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _depth_route_fwd_impl(h, q, id_logit, k, a0, a1, a2, a3, a4, eps)

    @_op_depth_route_fwd.register_fake
    def _fake_depth_route_fwd(h, q, id_logit, k, a0, a1, a2, a3, a4, eps):
        d = h.size(-1)
        n = h.numel() // d
        return (
            h.new_empty(h.shape, dtype=torch.float32),
            h.new_empty((n, k + 1), dtype=torch.float32),
            h.new_empty((n,), dtype=torch.float32),
        )

    @torch.library.custom_op("kora::depth_route_bwd", mutates_args=())
    def _op_depth_route_bwd(
        h: torch.Tensor,
        q: torch.Tensor,
        id_logit: torch.Tensor,
        k: int,
        a0: torch.Tensor,
        a1: torch.Tensor,
        a2: torch.Tensor,
        a3: torch.Tensor,
        a4: torch.Tensor,
        w: torch.Tensor,
        scale: torch.Tensor,
        dy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _depth_route_bwd_impl(h, q, id_logit, k, a0, a1, a2, a3, a4, w, scale, dy)

    @_op_depth_route_bwd.register_fake
    def _fake_depth_route_bwd(h, q, id_logit, k, a0, a1, a2, a3, a4, w, scale, dy):
        return (
            torch.empty_like(h),
            torch.empty_like(q),
            torch.empty_like(id_logit),
            torch.empty_like(a0),
            torch.empty_like(a1) if k > 1 else h.new_empty((0,)),
            torch.empty_like(a2) if k > 2 else h.new_empty((0,)),
            torch.empty_like(a3) if k > 3 else h.new_empty((0,)),
            torch.empty_like(a4) if k > 4 else h.new_empty((0,)),
        )

    def _setup_depth_route(ctx, inputs, output):
        h, q, id_logit, k, a0, a1, a2, a3, a4, _eps = inputs
        _y, w, scale = output
        ctx.k = k
        ctx.save_for_backward(h, q, id_logit, w, scale, a0, a1, a2, a3, a4)

    def _bwd_depth_route(ctx, dy, _dw, _dscale):
        h, q, id_logit, w, scale, a0, a1, a2, a3, a4 = ctx.saved_tensors
        if dy is None:
            dy = torch.zeros_like(h)
        k = ctx.k
        dh, dq, did, da0, da1, da2, da3, da4 = torch.ops.kora.depth_route_bwd(
            h, q, id_logit, k, a0, a1, a2, a3, a4, w, scale, dy.contiguous(),
        )
        return (
            dh, dq, did, None,
            da0,
            da1 if k > 1 else None,
            da2 if k > 2 else None,
            da3 if k > 3 else None,
            da4 if k > 4 else None,
            None,
        )

    _op_depth_route_fwd.register_autograd(_bwd_depth_route, setup_context=_setup_depth_route)

    @torch.library.custom_op("kora::canon_conv_fwd", mutates_args=())
    def _op_canon_conv_fwd(
        x: torch.Tensor,
        weight: torch.Tensor,
        rel: torch.Tensor,
    ) -> torch.Tensor:
        return _canon_fwd_impl(x, weight, rel)

    @_op_canon_conv_fwd.register_fake
    def _fake_canon_conv_fwd(x, weight, rel):
        return torch.empty_like(x)

    @torch.library.custom_op("kora::canon_conv_bwd", mutates_args=())
    def _op_canon_conv_bwd(
        x: torch.Tensor,
        weight: torch.Tensor,
        rel: torch.Tensor,
        dy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _canon_bwd_impl(x, weight, rel, dy)

    @_op_canon_conv_bwd.register_fake
    def _fake_canon_conv_bwd(x, weight, rel, dy):
        return torch.empty_like(x), torch.empty_like(weight)

    def _setup_canon_conv(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _bwd_canon_conv(ctx, dy):
        x, weight, rel = ctx.saved_tensors
        if dy is None:
            dy = torch.zeros_like(x)
        dx, dw = torch.ops.kora.canon_conv_bwd(x, weight, rel, dy.contiguous())
        return dx, dw, None

    _op_canon_conv_fwd.register_autograd(_bwd_canon_conv, setup_context=_setup_canon_conv)

    @torch.library.custom_op("kora::grouped_relu2_fwd", mutates_args=())
    def _op_grouped_relu2_fwd(
        rows: torch.Tensor,
        counts: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        pre_transposed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _grouped_relu2_fwd_impl(rows, counts, up, down, pre_transposed)

    @_op_grouped_relu2_fwd.register_fake
    def _fake_grouped_relu2_fwd(rows, counts, up, down, pre_transposed):
        m, k = rows.shape
        n = up.size(2) if pre_transposed else up.size(1)
        return (
            rows.new_empty((m, k)),
            rows.new_empty((m, n)),
            counts.new_empty((counts.numel(),), dtype=torch.int32),
        )

    @torch.library.custom_op("kora::grouped_relu2_bwd", mutates_args=())
    def _op_grouped_relu2_bwd(
        rows: torch.Tensor,
        counts: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        h_relu: torch.Tensor,
        ends: torch.Tensor,
        dout: torch.Tensor,
        pre_transposed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _grouped_relu2_bwd_impl(rows, counts, up, down, h_relu, ends, dout, pre_transposed)

    @_op_grouped_relu2_bwd.register_fake
    def _fake_grouped_relu2_bwd(rows, counts, up, down, h_relu, ends, dout, pre_transposed):
        return torch.empty_like(rows), torch.empty_like(up), torch.empty_like(down)

    def _setup_grouped_relu2(ctx, inputs, output):
        rows, counts, up, down, pre_transposed = inputs
        _out, h_relu, ends = output
        ctx.save_for_backward(rows, counts, up, down, h_relu, ends)
        ctx.pre_transposed = pre_transposed

    def _bwd_grouped_relu2(ctx, dout, _dh, _de):
        rows, counts, up, down, h_relu, ends = ctx.saved_tensors
        if dout is None:
            dout = torch.zeros_like(rows)
        d_rows, d_up, d_down = torch.ops.kora.grouped_relu2_bwd(
            rows, counts, up, down, h_relu, ends, dout.contiguous(), ctx.pre_transposed,
        )
        return d_rows, None, d_up, d_down, None

    _op_grouped_relu2_fwd.register_autograd(_bwd_grouped_relu2, setup_context=_setup_grouped_relu2)


def grouped_relu2(rows, counts, up, down, *, pre_transposed=False):
    """Two device-side ragged linear maps on contiguous expert-sorted rows."""
    if not HAS_TRITON or not rows.is_cuda:
        raise RuntimeError("The ragged product needs CUDA Triton")
    if up.shape != down.transpose(1, 2).shape or len(up) != counts.numel():
        raise ValueError("Invalid grouped ReLU-squared layout")
    if _HAS_CUSTOM_OP:
        out, _, _ = torch.ops.kora.grouped_relu2_fwd(
            rows.contiguous(), counts.contiguous(), up.contiguous(), down.contiguous(),
            bool(pre_transposed),
        )
        return out
    ends = counts.cumsum(0, dtype=torch.int32)
    if _supports_native_grouped_mm(rows.device) and rows.dtype == torch.bfloat16:
        with torch.autocast("cuda", enabled=False):
            r = rows.contiguous()
            dt = r.dtype
            up_arg = up if pre_transposed else up.transpose(1, 2)
            down_arg = down if pre_transposed else down.transpose(1, 2)
            h = F.grouped_mm(r, up_arg, offs=ends, out_dtype=dt)
            h = _relu2_fast(h)
            return F.grouped_mm(h, down_arg, offs=ends, out_dtype=dt)
    tiles = _tile_ends(counts)
    with torch.autocast("cuda", enabled=False):
        up_nk = up.transpose(1, 2).contiguous() if pre_transposed else up.contiguous()
        down_kn = down.transpose(1, 2).contiguous() if pre_transposed else down.contiguous()
        a = _RaggedLinear.apply(rows.contiguous(), up_nk, ends, tiles, False)
        return _RaggedLinear.apply(_relu2_fast(a), down_kn, ends, tiles, False)

