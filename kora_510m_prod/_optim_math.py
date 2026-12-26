"""FP32 NorMuon and Sinkhorn reference equations from Kora V11."""

import math
import torch

MUON_PEAK = 0.02
ADAM_PEAK = 4e-4
MUON_MOMENTUM = 0.95
FAST_QUINTIC = (3.4445, -4.7750, 2.0315)
REFINE_QUINTIC = (15.0 / 8.0, -5.0 / 4.0, 3.0 / 8.0)


def muon_multiplier(rows, cols, peak=MUON_PEAK):
    # A shared schedule fraction. The peak is defined before the tall-matrix correction.
    # peak=None selects the alternative 0.2*sqrt(max(R,C)) Adam RMS reference.
    base = 0.2 * math.sqrt(cols) if peak is None else peak / ADAM_PEAK
    return base * math.sqrt(max(1.0, rows / cols))


def polar5(g, dtype=None, *, classic=False):
    """Five quintic iterations on the short side. Supports [R,C] or [N,R,C]."""
    if g.ndim not in (2, 3) or min(g.shape[-2:]) == 0:
        raise ValueError("expected nonempty matrices")
    rows, cols = g.shape[-2:]
    dtype = dtype or (torch.bfloat16 if g.is_cuda else torch.float32)
    with torch.autocast(g.device.type, enabled=False):
        x = g.float().reshape(-1, rows, cols)
        # Normalize separately, including on batched updates. A zero matrix stays zero.
        x = (x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)).to(dtype)
        if rows > cols:
            x = x.mT
        # The first three polynomials expand small singular values. The final
        # two interpolate toward a quintic with a fixed point at one.
        for i in range(5):
            a, b, c = FAST_QUINTIC
            gram = torch.bmm(x, x.mT)
            if i == 0 and not classic:
                # ||X||_2 <= ||(XX^T)^2||_F^(1/4). Reuse the square already
                # required by the quintic. This tighter bound costs no extra GEMM.
                square = torch.bmm(gram, gram)
                scale = 0.97 * square.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12).pow(
                    -0.25
                )
                s2 = scale.square()
                x = (x.float() * scale).to(dtype)
                correction = (gram.float() * (b * s2) + square.float() * (c * s2.square())).to(dtype)
            elif i >= 3 and not classic:
                # RMS singular-value energy (trace / short side) is already
                # available. Low-energy updates need more expansion of small modes.
                energy = gram.diagonal(dim1=-2, dim2=-1).float().mean(-1)[:, None, None]
                expansion = ((0.80 - energy) / 0.30).clamp(0.0, 1.0)
                a0, a1, a2 = [
                    ref + (fast - ref) * expansion
                    for fast, ref in zip(FAST_QUINTIC, REFINE_QUINTIC, strict=True)
                ]
                square = torch.bmm(gram, gram)
                correction = (gram.float() * a1 + square.float() * a2).to(dtype)
                x = (x.float() * a0 + torch.bmm(correction, x).float()).to(dtype)
                continue
            else:
                correction = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.baddbmm(x, correction, x, beta=a)
        return (x.mT if rows > cols else x).reshape_as(g)

def normalize_rows(polar, ema):
    """Update the FP32 physical-output-row EMA and preserve each polar norm.

    The row energy sums are proportional to squared Frobenius norms. No
    matrix or layer shares a scale. A zero direction remains exactly zero.
    """
    if ema.shape != (*polar.shape[:-1], 1) or ema.dtype != torch.float32:
        raise ValueError("one FP32 state per output row required")
    u = polar.float()
    energy = u.square().mean(-1, keepdim=True)
    ema.lerp_(energy, 0.05)
    inv = (ema.sqrt() + 1e-8).reciprocal()
    denominator = (energy * inv.square()).sum(-2, keepdim=True)
    ratio = (energy.sum(-2, keepdim=True) / denominator.clamp_min(1e-30)).sqrt()
    return u * (inv * ratio)


def cautious_source(weight, direction):
    """The positive direction will be subtracted. Only shrink aligned weights."""
    return torch.where(weight * direction > 0, weight, 0.0)


def block_polar(g, row_ema, shapes):
    """Split the physical Q or packed KV before both polar5 and norm preservation.

    Vectorize heads and layers together. V stays one rectangular matrix per layer.
    Both lookahead and row state are in physical (layer, output, input) order.
    """
    batch = g.size(0)
    offset = 0
    updates = []
    for copies, rows, cols in shapes:
        end = offset + copies * rows
        tile = g[:, offset:end].reshape(batch * copies, rows, cols)
        # A single packed KV matrix can produce a partially aliased view.
        ema = row_ema[:, offset:end].reshape(batch * copies, rows, 1).clone()
        updates.append(normalize_rows(polar5(tile), ema).reshape(batch, -1, cols))
        # Reshaping just the K part can allocate a copy because V follows it.
        row_ema[:, offset:end].copy_(ema.reshape(batch, -1, 1))
        offset = end
    if offset != g.size(1):
        raise ValueError("incomplete Muon decomposition")
    return torch.cat(updates, 1)


class ReferenceNorMuon(torch.optim.Optimizer):
    """Nesterov EMA, shape-batched polar updates and decoupled weight decay."""

    def __init__(self, groups):
        super().__init__(groups, dict(momentum=MUON_MOMENTUM, weight_decay=0.03))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad for p in params]
            buffers = []
            for p in params:
                st = self.state[p]
                if not st:
                    st["momentum_buffer"] = torch.zeros_like(p)
                    if group.get("normuon"):
                        st["row_ema"] = p.new_zeros((*p.shape[:-1], 1), dtype=torch.float32)
                    st["step"] = 0
                st["step"] += 1
                buffers.append(st["momentum_buffer"])
            mu, lr = group["momentum"], group["lr"]
            stacked = params[0].ndim == 3
            states = [self.state[p]["row_ema"] for p in params] if group.get("normuon") else []
            # Keep each layer's state in physical order. Only matrix-batch
            # dimensions are combined. M1 uses the 2-D CPU lerp epilogue.
            if stacked and not params[0].is_cuda:
                params, grads, buffers, states = (
                    [matrix for tensor in group_tensors for matrix in tensor.unbind()]
                    for group_tensors in (params, grads, buffers, states)
                )
                torch._foreach_lerp_(buffers, grads, 1.0 - mu)
                lookahead = torch.stack(
                    [g.lerp(b, mu) for g, b in zip(grads, buffers, strict=True)]
                )
            else:
                torch._foreach_lerp_(buffers, grads, 1.0 - mu)
                batch = torch.cat if stacked else torch.stack
                lookahead = batch(grads).lerp_(batch(buffers), mu)

            def unpack(t):
                if params[0].ndim == 3:
                    return list(t.split(params[0].size(0)))
                return list(t.unbind())

            if states:
                ema = torch.cat(states) if states[0].ndim == 3 else torch.stack(states)
                if group.get("split"):
                    update = block_polar(lookahead, ema, group["split"])
                else:
                    update = normalize_rows(polar5(lookahead), ema)
                torch._foreach_copy_(states, unpack(ema))
            else:
                update = polar5(lookahead).float()
            if group.get("cwd"):
                # Exactly one masked shrink from the original weights.
                weights = torch.cat(params) if params[0].ndim == 3 else torch.stack(params)
                source = cautious_source(weights, update)
                torch._foreach_add_(params, unpack(source), alpha=-lr * group["weight_decay"])
            else:
                torch._foreach_mul_(params, 1.0 - lr * group["weight_decay"])
            torch._foreach_add_(params, unpack(update), alpha=-lr)

BALANCE_K = 11
BALANCE_TAU = 1e-3
BALANCE_EPS = 1e-20
REPORT_GAMMA = 0.18
# Kora uses a separate 0.02 peak for polar5. Balanced updates have unit
# active-row RMS. Calibrate them against the AdamW reference on the same
# clipped gradients, never against a tall-matrix Muon multiplier.
# Rounded minimax calibration on the three physical first-step direction RMS values.
SINK_GAMMA = 0.98


def balance_direction(lookahead, *, steps=BALANCE_K):
    """Algorithm 1, lines 3-17. Mask once, then alternate rows/columns."""
    if steps <= 0 or steps % 2 == 0 or lookahead.ndim != 2:
        raise ValueError("expected a matrix and an odd positive iteration count")
    rho = torch.linalg.vector_norm(lookahead, dim=1, keepdim=True)
    u = lookahead.masked_fill(rho <= BALANCE_TAU * rho.mean(), 0.0)
    for i in range(steps):
        length = torch.linalg.vector_norm(u, dim=1 - i % 2, keepdim=True)
        u = u / (length + BALANCE_EPS)
    return u * math.sqrt(u.size(1))
