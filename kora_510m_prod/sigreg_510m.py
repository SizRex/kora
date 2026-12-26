"""Training-only Wave 12 / Kora v3.0 E2 masked, hinged Epps-Pulley statistics."""

import torch
import torch.nn.functional as F

E2_LAM_MAX = 0.006
E2_FLOOR = 0.020
E2_BETA_HINGE = 0.005
E2_START_FRAC = 0.05
E2_RAMP_END = 0.15
E2_SLICES = 16
E2_KNOTS = 9
E2_CHUNK = 2048
E2_STRIDE = 1


class FastSIGRegFn(torch.autograd.Function):
    """Chunked, zero-(G,K,N,M)-saved, analytic-backward Epps-Pulley SIGReg with per-group hinge.

    Vectorizes over all K=16 positive knots inside each N-chunk so kernel launch count is tiny
    (<=6 chunks at B6x1024) while peak scratch stays ~50-100 MiB and saved VRAM is O(G*K*M) (<100 KiB).
    Zero host synchronizations (.item() never called).
    """

    @staticmethod
    def forward(ctx, x, mask, A, t, target, wt, floor: float, chunk: int):
        # x: (G, N, D), mask: (N,), A: (G, D, M), t/target/wt: (K,) for k=1..K
        G, N, D = x.shape
        M = A.size(-1)
        K = t.size(0)
        m = mask.float()
        denom = m.sum().clamp_min(1.0)
        t_view = t.view(1, K, 1, 1)

        ecf_r = x.new_zeros((G, K, M), dtype=torch.float32)
        ecf_i = x.new_zeros((G, K, M), dtype=torch.float32)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            p = torch.bmm(x[:, s:e, :].float(), A)  # (G, C, M)
            mc = m[s:e].view(1, 1, e - s, 1)
            th = t_view * p.unsqueeze(1)  # (G, K, C, M)
            ecf_r.add_((th.cos() * mc).sum(dim=2))
            ecf_i.add_((th.sin() * mc).sum(dim=2))

        ecf_r.div_(denom)
        ecf_i.div_(denom)
        dr = ecf_r - target.view(1, K, 1)
        di = ecf_i
        per_g = ((dr.square() + di.square()) * wt.view(1, K, 1)).sum(dim=1).mean(dim=1)  # (G,)
        active = (per_g > floor).float()
        loss = (per_g - floor).clamp_min(0.0).mean()
        ctx.save_for_backward(x, m, A, t, wt, dr, di, active, denom)
        ctx.chunk = chunk
        return loss, per_g.detach()

    @staticmethod
    def backward(ctx, grad_loss, _):
        x, m, A, t, wt, dr, di, active, denom = ctx.saved_tensors
        G, N, D = x.shape
        M = A.size(-1)
        K = t.size(0)
        chunk = ctx.chunk
        t_view = t.view(1, K, 1, 1)

        scale = (grad_loss.float() * (2.0 / (G * M)) / denom) * active  # (G,)
        w_t = (wt * t).view(1, K, 1)
        coeff_r = (dr * w_t * scale.view(G, 1, 1)).unsqueeze(2)  # (G, K, 1, M)
        coeff_i = (di * w_t * scale.view(G, 1, 1)).unsqueeze(2)  # (G, K, 1, M)

        dx = torch.empty_like(x)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            p = torch.bmm(x[:, s:e, :].float(), A)  # (G, C, M)
            th = t_view * p.unsqueeze(1)  # (G, K, C, M)
            dp = (coeff_i * th.cos() - coeff_r * th.sin()).sum(dim=1)  # (G, C, M)
            dp.mul_(m[s:e].view(1, e - s, 1))
            dx[:, s:e, :] = torch.bmm(dp, A.mT).to(x.dtype)
        return dx, None, None, None, None, None, None, None


class AdaFastSIGRegFn(torch.autograd.Function):
    """E2 AdaSemReg: chunked analytic-backward ECF SIGReg with softplus hinge and reader weights.

    Zero host synchronizations, static projection shape, O(G*K*M) saved state.
    """

    @staticmethod
    def forward(ctx, x, mask, A, t, target, wt, group_weights, floor: float, beta_h: float, chunk: int):
        G, N, _D = x.shape
        M = A.size(-1)
        K = t.size(0)
        m = mask.float()
        denom = m.sum().clamp_min(1.0)
        t_view = t.view(1, K, 1, 1)

        ecf_r = x.new_zeros((G, K, M), dtype=torch.float32)
        ecf_i = x.new_zeros((G, K, M), dtype=torch.float32)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            p = torch.bmm(x[:, s:e, :].float(), A)
            mc = m[s:e].view(1, 1, e - s, 1)
            th = t_view * p.unsqueeze(1)
            ecf_r.add_((th.cos() * mc).sum(dim=2))
            ecf_i.add_((th.sin() * mc).sum(dim=2))

        ecf_r.div_(denom)
        ecf_i.div_(denom)
        dr = ecf_r - target.view(1, K, 1)
        di = ecf_i
        per_g = ((dr.square() + di.square()) * wt.view(1, K, 1)).sum(dim=1).mean(dim=1)
        u = (per_g - floor) / beta_h
        phi = beta_h * F.softplus(u)
        dphi = torch.sigmoid(u)
        loss = (phi * group_weights).sum()
        ctx.save_for_backward(x, m, A, t, wt, dr, di, group_weights * dphi, denom)
        ctx.chunk = chunk
        return loss, per_g.detach()

    @staticmethod
    def backward(ctx, grad_loss, _):
        x, m, A, t, wt, dr, di, gw_dphi, denom = ctx.saved_tensors
        G, N, _D = x.shape
        M = A.size(-1)
        K = t.size(0)
        chunk = ctx.chunk
        t_view = t.view(1, K, 1, 1)

        scale = (grad_loss.float() * (2.0 / M) / denom) * gw_dphi
        w_t = (wt * t).view(1, K, 1)
        coeff_r = (dr * w_t * scale.view(G, 1, 1)).unsqueeze(2)
        coeff_i = (di * w_t * scale.view(G, 1, 1)).unsqueeze(2)

        dx = torch.empty_like(x)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            p = torch.bmm(x[:, s:e, :].float(), A)
            th = t_view * p.unsqueeze(1)
            dp = (coeff_i * th.cos() - coeff_r * th.sin()).sum(dim=1)
            dp.mul_(m[s:e].view(1, e - s, 1))
            dx[:, s:e, :] = torch.bmm(dp, A.mT).to(x.dtype)
        return dx, None, None, None, None, None, None, None, None, None


class MaskedSIGReg(torch.nn.Module):
    """Stateless-parameter (0 learnable params) Epps-Pulley SIGReg module."""

    def __init__(self, knots: int = 17, t_max: float = 3.0):
        super().__init__()
        t_full = torch.linspace(0.0, t_max, knots, dtype=torch.float32)
        dt = t_max / (knots - 1)
        w_full = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        w_full[[0, -1]] = dt
        target_full = torch.exp(-0.5 * t_full.square())
        # Skip k=0 (t=0 -> cos=1, sin=0 -> identically zero contribution)
        self.register_buffer("t", t_full[1:].contiguous(), persistent=False)
        self.register_buffer("target", target_full[1:].contiguous(), persistent=False)
        self.register_buffer("wt", (w_full * target_full)[1:].contiguous(), persistent=False)

    def forward(self, x, valid, *, slices, floor, stride=6, chunk=1024):
        # The default generator is captured by CUDA Graphs and saved at checkpoints.
        # Tensor indexing keeps the number of sampled positions fixed on every replay.
        with torch.autocast(x.device.type, enabled=False):
            groups, n, dim = x.shape
            if stride > 1 and n >= stride * 64:
                indices = torch.arange(n // stride, device=x.device) * stride
                indices = indices + torch.randint(stride, (), device=x.device)
                x = x.index_select(1, indices)
                valid = valid.index_select(0, indices)
            basis = torch.randn(groups, dim, slices, device=x.device, dtype=torch.float32)
            basis = F.normalize(basis, dim=1)
            loss, scores = FastSIGRegFn.apply(
                x.float(), valid, basis, self.t, self.target, self.wt, floor, chunk
            )
            return loss * valid.any(), scores.detach()

    def ada_forward(
        self,
        x,
        valid,
        group_weights,
        *,
        slices: int = E2_SLICES,
        floor: float = E2_FLOOR,
        beta_h: float = E2_BETA_HINGE,
        stride: int = E2_STRIDE,
        chunk: int = E2_CHUNK,
        generator=None,
    ):
        """E2 AdaSemReg forward using CUDA-Graph-safe default RNG unless generator is provided."""
        with torch.autocast(x.device.type, enabled=False):
            groups, n, dim = x.shape
            if stride > 1 and n >= stride * 64:
                indices = torch.arange(n // stride, device=x.device) * stride
                indices = indices + torch.randint(stride, (), generator=generator, device=x.device)
                x = x.index_select(1, indices)
                valid = valid.index_select(0, indices)
            basis = torch.randn(
                groups, dim, slices, generator=generator, device=x.device, dtype=torch.float32
            )
            basis = F.normalize(basis, dim=1)
            loss, scores = AdaFastSIGRegFn.apply(
                x.float(),
                valid,
                basis,
                self.t,
                self.target,
                self.wt,
                group_weights.to(device=x.device, dtype=torch.float32),
                float(floor),
                float(beta_h),
                int(chunk),
            )
            return loss * valid.any(), scores.detach()

