"""Five physical-shape buckets with zero padding and a true short-side trace.

All ownership, persistent state and hyperparameters remain in the v11/v25
optimizers. The accelerated plan is transient and safe to rebuild after load.
"""

from __future__ import annotations

import math

import torch

import rocm_fast as p2
from rocm_kernels_pass3 import check, launch


class MuonPlan(p2._MuonPlan):
    """Reuse the checked FP32 P2 descriptor upload, prologue and row EMA."""

    def __init__(self, opt, *, symmetric=True, fused=True):
        super().__init__(opt, symmetric)
        self.fused = fused
        self.group_ids = tuple(id(g) for g in opt.param_groups)
        merged = {}
        for (r, ld, norm, cwd), rows in self.batches.items():
            short = {32: 64, 128: 256}.get(r, r)
            check(
                (short, ld) in ((64, 512), (256, 512), (512, 576), (512, 1152), (512, 2304)),
                ("unsupported Muon shape", short, ld),
            )
            check(norm and cwd, "expected NorMuon and cautious decay")
            for p, group, pos, row, m, n in rows:
                check(
                    min(m, n) <= short
                    and max(m, n) <= ld
                    and pos + m * n <= p.numel()
                    and row + m <= p.numel() // n
                    and m * n % 4 == 0
                    and pos % 4 == 0,
                    "invalid physical Muon slice",
                )
            merged.setdefault((short, ld, norm, cwd), []).extend(rows)
        self.batches = merged

    def step(self):
        if self.group_ids != tuple(id(g) for g in self.opt.param_groups):
            self.__init__(self.opt, symmetric=self.symmetric, fused=self.fused)
        return super().step()

    def shapes(self):
        return sorted([len(v), r, ld] for (r, ld, _, _), v in self.batches.items())

    def batch(self, table, r, ld, normalized, cautious):
        batch = len(table)
        n = (r * ld + 2047) // 2048
        part = table.new_empty((batch, n), dtype=torch.float32)
        scale = part.new_empty(batch)
        x = table.new_empty((batch, r, ld), dtype=torch.bfloat16)
        tiles = (ld // 32, r // 32, batch)
        p2._launch("mu_momentum", (n, batch, 1), part, table)
        p2._launch("mu_reduce", batch, scale, part, n)
        p2._launch("mu_pack", tiles, x, table, scale)
        x = polar(x, table, self.symmetric, self.fused)
        inv = part.new_empty((batch, ld))
        energy = torch.empty_like(inv)
        p2._launch("mu_rows", (ld // 32, batch, 1), inv, energy, x, table, r, ld)
        p2._launch("mu_ratio", batch, scale, inv, energy, table, ld)
        p2._launch("mu_apply", tiles, x, table, inv, scale, int(normalized), int(cautious))


def polar(x, table, symmetric=True, fused=True):
    batch, r, ld = x.shape
    check(
        r in (64, 256, 512)
        and ld % 32 == 0
        and table.shape == (batch, 64)
        and x.is_contiguous()
        and x.dtype == torch.bfloat16,
        "invalid polar layout",
    )
    coeff = x.new_empty((3, batch), dtype=torch.float32)
    a, b, c = coeff.unbind()
    n = (r * r + 2047) // 2048
    part = coeff.new_empty((batch, n))

    def gram_of(z):
        if symmetric and r == 512:
            out = z.new_empty((batch, r, r))
            p2._launch("polar_syrk", (36, batch, 1), out, z, z.size(2), threads=128)
            return out
        return torch.bmm(z, z.mT)

    def combine(u, v, alpha, beta=None):
        out = torch.empty_like(u)
        size = u[0].numel() // 8
        p2._launch(
            "polar_axpby8",
            ((size + 255) // 256, batch, 1),
            out,
            u,
            v,
            alpha,
            alpha if beta is None else beta,
            size,
            int(beta is None),
        )
        return out

    for i in range(5):
        gram = gram_of(x)
        if i == 0:
            sq = gram_of(gram) if symmetric else torch.bmm(gram, gram)
            p2._launch("mu_square_norm", (n, batch, 1), part, sq, r * r // 8)
            p2._launch("mu_coeff", batch, coeff, part, gram, n, r, 1)
            scaled = torch.empty_like(x)
            p2._launch("polar_scale8", ((r * ld + 2047) // 2048, batch, 1), scaled, x, a, r * ld // 8)
            x = scaled
            correction = combine(gram, sq, b, c)
            del scaled, sq
        else:
            if i >= 3:
                launch("true_trace", batch, coeff, gram, table, r)
            if symmetric and fused and r == 512:
                correction = torch.empty_like(gram)
                launch("gram_poly", (36, batch, 1), correction, gram, coeff, int(i >= 3))
            elif i < 3:
                correction = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
            else:
                correction = combine(gram, gram_of(gram) if symmetric else torch.bmm(gram, gram), b, c)
        if i >= 3:
            x = combine(x, torch.bmm(correction, x), a)
        else:
            x = torch.baddbmm(x, correction, x, beta=3.4445)
        del gram, correction
    return x


@torch.no_grad()
def balanced_matrix(p, g, momentum, beta, rate):
    rows, cols = p.shape
    check(
        cols in (16, 64, 512)
        and 1 <= rows <= 262144
        and rows * cols <= 16385 * 512
        and 0.5 <= beta < 1.0
        and math.isfinite(rate)
        and all(
            t.shape == p.shape
            and t.is_contiguous()
            and t.device == p.device
            and t.is_cuda
            and t.dtype == torch.float32
            and t.data_ptr() % 16 == 0
            for t in (p, g, momentum)
        ),
        "unsupported balanced table",
    )
    w = min(32, cols // 4)
    start_rows = 256 // w
    tile_rows = 8192 // cols
    blocks = (rows + tile_rows - 1) // tile_rows
    rho = p.new_empty(rows)
    u = torch.empty_like(p)
    part = p.new_empty((cols, blocks))
    col = p.new_ones(cols)
    launch(
        "balance_momentum",
        (rows + start_rows - 1) // start_rows,
        rho,
        u,
        momentum,
        g,
        rows,
        cols,
        beta,
        1.0 - beta,
    )
    threshold = rho.mean() * 0.001
    for phase in range(6):
        launch("balance_sweep", blocks, u, p, part, rho, threshold, col, rows, cols, phase, rate)
        if phase < 5:
            launch("balance_columns", cols, col, part, blocks)
    torch.autograd.graph.increment_version((p, momentum))


@torch.no_grad()
def balanced_step(opt):
    """Only original BalancedNesterov (11 sweeps, no decay), never H1."""
    check(type(opt).__name__ == "BalancedNesterov", "wrong optimizer kind")
    for group in opt.param_groups:
        check(group["weight_decay"] == 0.0, "balanced decay")
        rate = float(group["lr"] * group["gamma"])
        for p in group["params"]:
            if p.grad is None:
                continue
            state = opt.state[p]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(p)
                state["step"] = 0
            balanced_matrix(p, p.grad, state["momentum_buffer"], float(group["momentum"]), rate)
            state["step"] += 1
