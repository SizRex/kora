"""CPU-only bounded-address interpretation of the bundled Triton tile equations.

This checks indexing, masked tails and derivatives. It cannot certify GPU lowering,
race behavior, performance or graph capture.
"""

import ast
import itertools
import math
from pathlib import Path
from types import FunctionType, SimpleNamespace

import torch
import torch.nn.functional as F

import blackwell_flash_copydoc_ce as flash
import blackwell_triton_ops as ops
from model_510m import CanonConv, DepthRoute, MHC2, document_layout

ROOT = Path(__file__).resolve().parent
EPS = 1e-5


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def difference(a, b):
    check(a.shape == b.shape and a.dtype == b.dtype, "shape or dtype mismatch")
    check(a.device.type == b.device.type == "cpu", "unexpected accelerator")
    error = float((a.detach() - b.detach()).abs().max()) if a.numel() else 0.0
    check(error < EPS, f"maximum error {error:.9g} exceeds tolerance")
    return error


class _Address:
    """An element offset into a contiguous CPU tensor, with checked bounds."""

    def __init__(self, base, offset=0):
        self.base, self.offset = base, offset

    def __add__(self, offset):
        return _Address(self.base, self.offset + offset)

    def __sub__(self, offset):
        return _Address(self.base, self.offset - offset)

    @property
    def dtype(self):
        return SimpleNamespace(element_ty=self.base.dtype)

    def indices(self, mask):
        idx = torch.as_tensor(self.offset).long()
        active = torch.as_tensor(mask).bool()
        idx, active = torch.broadcast_tensors(idx, active)
        live = idx[active]
        check(bool(((live >= 0) & (live < self.base.numel())).all()), "out-of-bounds kernel index")
        return idx, active


class _TorchTiles:
    """CPU semantics for the few tile operations used by this file.

    This exercises the very same index expressions and derivatives without
    importing a device driver. It does not validate Triton's lowering or codegen.
    """

    float32, bfloat16, int32 = torch.float32, torch.bfloat16, torch.int32
    arange = staticmethod(torch.arange)
    sigmoid = staticmethod(torch.sigmoid)
    sum = staticmethod(torch.sum)
    sqrt = staticmethod(torch.sqrt)
    rsqrt = staticmethod(torch.rsqrt)
    trans = staticmethod(torch.t)
    static_range = staticmethod(range)

    def program_id(self, dim):
        return self.ids[dim]

    @staticmethod
    def full(shape, value, dtype):
        return torch.full(shape, value, dtype=dtype)

    @staticmethod
    def dot(a, b, acc=0., input_precision=None):
        return acc + a.float() @ b.float()

    @staticmethod
    def cdiv(a, b):
        return (a + b - 1) // b

    @staticmethod
    def load(ptr, mask=True, other=0.0):
        idx, active = ptr.indices(mask)
        return torch.where(active, ptr.base[torch.where(active, idx, 0)], ptr.base.new_full((), other))

    @staticmethod
    def store(ptr, value, mask=True):
        idx, active = ptr.indices(mask)
        ptr.base[idx[active]] = value.to(ptr.base.dtype).expand_as(idx)[active]

    int8 = torch.int8
    zeros = staticmethod(torch.zeros)
    exp = staticmethod(torch.exp)
    log = staticmethod(torch.log)
    abs = staticmethod(torch.abs)
    where = staticmethod(lambda condition, a, b: torch.where(torch.as_tensor(condition), a, b))
    maximum = staticmethod(lambda a, b: torch.maximum(torch.as_tensor(a), torch.as_tensor(b)))
    minimum = staticmethod(lambda a, b: torch.minimum(torch.as_tensor(a), torch.as_tensor(b)))
    max = staticmethod(lambda a, axis: torch.amax(a, dim=axis))
    min = staticmethod(lambda a, axis: torch.amin(a, dim=axis))

    @staticmethod
    def atomic_add(ptr, value, mask=True):
        idx, active = ptr.indices(mask)
        ptr.base.index_add_(0, idx[active].flatten(), value.to(ptr.base.dtype).expand_as(idx)[active].flatten())

    def __init__(self):
        tree = ast.parse((ROOT / "blackwell_triton_ops.py").read_text(encoding="ascii"))
        definitions = []
        for stmt in tree.body:
            if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "HAS_TRITON":
                for fn in stmt.body:
                    fn.decorator_list.clear()
                    for arg in fn.args.args:
                        arg.annotation = None
                    definitions.append(fn)
        # Interpret the exact vendored Flash kernels with the same checked pointers.
        tree = ast.parse((ROOT / "blackwell_flash_copydoc_ce.py").read_text(encoding="utf-8"))
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef) and any(
                ast.unparse(d) == "_triton_jit" for d in fn.decorator_list
            ):
                fn.decorator_list.clear()
                for arg in fn.args.args:
                    arg.annotation = None
                definitions.append(fn)
        self.scope = {"tl": self}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), "<CPU tiles>", "exec"), self.scope)
        self.used = set()

    def run(self, name, grid, *args, **kwargs):
        tensors = [t for t in args if torch.is_tensor(t)]
        check(all(t.device.type == "cpu" and t.is_contiguous() for t in tensors), "invalid tile storage")
        packed = tuple(_Address(t.view(-1)) if torch.is_tensor(t) else t for t in args)
        for self.ids in itertools.product(*(range(size) for size in grid)):
            self.scope[name](*packed, **kwargs)
        self.used.add(name)


def tile_audit():
    torch.random.default_generator.manual_seed(9311)
    tl = _TorchTiles()
    worst = 0.0

    def compare_tiles(*pairs):
        nonlocal worst
        for a, b in pairs:
            worst = max(worst, difference(a, b))

    for d, block in ((13, 16), (512, 512), (768, 1024)):
        n, bm = 7, 4
        hc = MHC2(SimpleNamespace(d=d, blackwell_triton=False))
        w = hc.proj.weight.detach()
        x = torch.randn(n, 2, d)
        y, c, inv = torch.empty(n, d), torch.empty(4, n, 1), torch.empty(n)
        tl.run("_hc_read_fwd", (n,), x, w, y, c, inv, n, d, block, False)
        x.requires_grad_()
        read, control = hc(x)
        delta = torch.randn_like(y)
        out = torch.empty_like(x)
        tl.run("_hc_write_fwd", (tl.cdiv(n, bm),), x.detach(), c[0], c[2], c[3], delta, out, n, d, block, bm)
        written = hc.write(x, control, delta.requires_grad_())
        compare_tiles((y, read), (out, written))
        gy, gz = torch.randn_like(y) * 0.01, torch.randn_like(x) * 0.01
        dxw, dd = torch.empty_like(x), torch.empty_like(delta)
        dc = [torch.empty_like(c[0]) for _ in range(3)]
        tl.run("_hc_write_bwd", (tl.cdiv(n, bm),), x.detach(), c[0], c[2], c[3], delta.detach(), gz,
               dxw, *dc, dd, n, d, block, bm, False)
        dxr, dl = torch.empty_like(x), torch.empty(4, n)
        tl.run("_hc_read_bwd", (n,), x.detach(), w, c, inv, gy, *dc, dxr, dl, n, d, block, False)
        part = torch.empty(tl.cdiv(n, 4), 4, 2*d)
        tl.run("_hc_proj_grad", (len(part), tl.cdiv(2*d, 64)), x.detach(), inv, dl, part,
               n, 2*d, 4, 64, False)
        dx, dw, ddelta = torch.autograd.grad((read, written), (x, hc.proj.weight, delta), (gy, gz))
        compare_tiles((dxr + dxw, dx), (dd, ddelta), (part.sum(0), dw))

        # Fused _hc_read_rms_fwd / _hc_read_rms_bwd (hoisted W + fused PartW) vs MHC2 + F.rms_norm
        rw = (torch.ones(d) + 0.1 * torch.randn(d)).requires_grad_()
        for bf16_proj in (False, True):
            y_rms = torch.empty(n, d)
            p_t, a_t, w0_t, w1_t = (torch.empty(n, 1) for _ in range(4))
            inv_hc_t, inv_rms_t = torch.empty(n), torch.empty(n)
            tl.run("_hc_read_rms_fwd", (n,), x.detach(), w, rw.detach(), y_rms,
                   p_t, a_t, w0_t, w1_t, inv_hc_t, inv_rms_t, d, block, 1e-5, bf16_proj)
            gy_r = torch.randn_like(y_rms) * 0.02
            dp_r, dw0_r, dw1_r = (torch.randn(n, 1) * 0.02 for _ in range(3))
            dx_r = torch.empty_like(x)
            dl_r = torch.empty(4, n)
            part_rw = torch.empty(tl.cdiv(n, bm), d)
            tl.run("_hc_read_rms_bwd", (tl.cdiv(n, bm),), x.detach(), w, rw.detach(),
                   p_t, a_t, w0_t, w1_t, inv_hc_t, inv_rms_t, gy_r, dp_r, dw0_r, dw1_r,
                   dx_r, dl_r, part_rw, n, d, block, bm, bf16_proj)
            part_w_r = torch.empty(tl.cdiv(n, 4), 4, 2 * d)
            tl.run("_hc_proj_grad", (len(part_w_r), tl.cdiv(2 * d, 64)), x.detach(), inv_hc_t, dl_r,
                   part_w_r, n, 2 * d, 4, 64, bf16_proj)
            dw_fused = part_w_r.sum(0)
            if bf16_proj:
                dw_fused = dw_fused.bfloat16().float()
            if not bf16_proj:
                x_ref = x.detach().clone().requires_grad_()
                h_ref, ctrl_ref = hc(x_ref)
                y_ref = F.rms_norm(h_ref, (d,), rw, 1e-5)
                compare_tiles((y_rms, y_ref), (p_t, ctrl_ref[0]), (w0_t, ctrl_ref[1]), (w1_t, ctrl_ref[2]))
                ref_dx_r, ref_dw_r, ref_drw = torch.autograd.grad(
                    (y_ref, ctrl_ref[0], ctrl_ref[1], ctrl_ref[2]),
                    (x_ref, hc.proj.weight, rw),
                    (gy_r, dp_r, dw0_r, dw1_r),
                )
                compare_tiles((dx_r, ref_dx_r), (dw_fused, ref_dw_r), (part_rw.sum(0), ref_drw))
            else:
                y_ref, p_ref, w0_ref, w1_ref, a_ref, ih_ref, ir_ref = ops._hc_read_rms_fwd_impl(
                    x.detach(), w, rw.detach(), 1e-5, True, False
                )
                ref_dx_r, ref_dw_r, ref_drw = ops._hc_read_rms_bwd_impl(
                    x.detach(), w, rw.detach(), p_ref, a_ref, w0_ref, w1_ref, ih_ref, ir_ref,
                    gy_r, dp_r, dw0_r, dw1_r, True,
                )
                ref_dw_r = ref_dw_r.bfloat16().float()
                # BF16 accumulation order can differ by 1 BF16 ULP (~1e-3); check tight BF16 tol.
                for a_v, b_v in ((y_rms, y_ref), (p_t, p_ref), (w0_t, w0_ref), (w1_t, w1_ref),
                                 (dx_r, ref_dx_r), (dw_fused, ref_dw_r), (part_rw.sum(0), ref_drw)):
                    err = float((a_v - b_v).abs().max())
                    check(err < 2e-3, f"bf16 hc_read_rms drift {err}")

        # Fused _hc_write_read_rms_fwd / _hc_write_read_rms_bwd vs unfused hc_write + hc_read_rms
        hc1 = MHC2(SimpleNamespace(d=d, blackwell_triton=False))
        w1_p = hc1.proj.weight.detach()
        rw1 = (torch.ones(d) + 0.1 * torch.randn(d)).requires_grad_()
        p0_in = torch.sigmoid(torch.randn(n, 1))
        w00_in = 2.0 * torch.sigmoid(torch.randn(n, 1))
        w01_in = 2.0 * torch.sigmoid(torch.randn(n, 1))
        delta0_in = torch.randn(n, d)
        x_mid_t = torch.empty_like(x)
        post_h_t = torch.empty(n, d)
        p1_t, a1_t, w10_t, w11_t = (torch.empty(n, 1) for _ in range(4))
        inv_hc1_t, inv_rms1_t = torch.empty(n), torch.empty(n)
        tl.run("_hc_write_read_rms_fwd", (n,),
               x.detach(), p0_in, w00_in, w01_in, delta0_in, w1_p, rw1.detach(),
               x_mid_t, post_h_t, p1_t, a1_t, w10_t, w11_t, inv_hc1_t, inv_rms1_t,
               d, block, 1e-5, False)
        x_r0 = x.detach().clone().requires_grad_()
        p0_r = p0_in.clone().requires_grad_()
        w00_r = w00_in.clone().requires_grad_()
        w01_r = w01_in.clone().requires_grad_()
        d0_r = delta0_in.clone().requires_grad_()
        x_mid_ref = hc.write(x_r0, (p0_r, w00_r, w01_r), d0_r)
        h1_ref, ctrl1_ref = hc1(x_mid_ref)
        post_h_ref = F.rms_norm(h1_ref, (d,), rw1, 1e-5)
        compare_tiles((x_mid_t, x_mid_ref), (post_h_t, post_h_ref),
                      (p1_t, ctrl1_ref[0]), (w10_t, ctrl1_ref[1]), (w11_t, ctrl1_ref[2]))
        dy_xm = torch.randn_like(x) * 0.02
        dy_ph = torch.randn_like(post_h_t) * 0.02
        dp1_g, dw10_g, dw11_g = (torch.randn(n, 1) * 0.02 for _ in range(3))
        dx_wr, dp0_wr, dw00_wr, dw01_wr, dd0_wr = (
            torch.empty_like(t) for t in (x, p0_in, w00_in, w01_in, delta0_in)
        )
        dl1_wr = torch.empty(4, n)
        part_rw1 = torch.empty(tl.cdiv(n, bm), d)
        tl.run("_hc_write_read_rms_bwd", (tl.cdiv(n, bm),),
               x.detach(), p0_in, w00_in, w01_in, delta0_in, w1_p, rw1.detach(),
               p1_t, a1_t, w10_t, w11_t, inv_hc1_t, inv_rms1_t,
               dy_xm, dy_ph, dp1_g, dw10_g, dw11_g,
               dx_wr, dp0_wr, dw00_wr, dw01_wr, dd0_wr, dl1_wr, part_rw1,
               n, d, block, bm, False, False)
        part_w1 = torch.empty(tl.cdiv(n, 4), 4, 2 * d)
        tl.run("_hc_proj_grad", (len(part_w1), tl.cdiv(2 * d, 64)), x_mid_t, inv_hc1_t, dl1_wr,
               part_w1, n, 2 * d, 4, 64, False)
        ref_grads = torch.autograd.grad(
            (x_mid_ref, post_h_ref, ctrl1_ref[0], ctrl1_ref[1], ctrl1_ref[2]),
            (x_r0, p0_r, w00_r, w01_r, d0_r, hc1.proj.weight, rw1),
            (dy_xm, dy_ph, dp1_g, dw10_g, dw11_g),
        )
        compare_tiles(
            (dx_wr, ref_grads[0]), (dp0_wr, ref_grads[1]), (dw00_wr, ref_grads[2]),
            (dw01_wr, ref_grads[3]), (dd0_wr, ref_grads[4]),
            (part_w1.sum(0), ref_grads[5]), (part_rw1.sum(0), ref_grads[6]),
        )

    # Fused _depth_route_fwd / _depth_route_bwd across K=1..5 and non-power-of-two D
    for d, block in ((13, 16), (64, 64), (768, 1024)):
        n, bm = 7, 4
        h_dr = torch.randn(n, d)
        dy_dr = torch.randn(n, d) * 0.05
        route = DepthRoute(SimpleNamespace(d=d, kv=2))
        q_dr = route.query.detach()
        id_dr = route.identity_logit.detach()
        all_ancs = [F.rms_norm(torch.randn(n, d), (d,), eps=1e-5) for _ in range(5)]
        for k in (1, 2, 3, 4, 5):
            a0 = all_ancs[0]
            a1 = all_ancs[1] if k > 1 else a0
            a2 = all_ancs[2] if k > 2 else a0
            a3 = all_ancs[3] if k > 3 else a0
            a4 = all_ancs[4] if k > 4 else a0
            y_dr = torch.empty(n, d)
            w_dr = torch.empty(n, k + 1)
            sc_dr = torch.empty(n)
            tl.run("_depth_route_fwd", (n,),
                   h_dr, q_dr, id_dr, a0, a1, a2, a3, a4, y_dr, w_dr, sc_dr,
                   d, k, block, 1e-5, math.log(k))
            dh_dr = torch.empty_like(h_dr)
            das = [torch.empty_like(a0) for _ in range(k)]
            part_q = torch.empty(tl.cdiv(n, bm), d)
            part_id = torch.empty(tl.cdiv(n, bm))
            tl.run("_depth_route_bwd", (tl.cdiv(n, bm),),
                   h_dr, q_dr, a0, a1, a2, a3, a4, w_dr, sc_dr, dy_dr,
                   dh_dr, das[0],
                   das[1] if k > 1 else das[0],
                   das[2] if k > 2 else das[0],
                   das[3] if k > 3 else das[0],
                   das[4] if k > 4 else das[0],
                   part_q, part_id, n, d, k, block, bm)
            h_ref = h_dr.unsqueeze(0).clone().requires_grad_()
            anc_refs = [a.unsqueeze(0).clone().requires_grad_() for a in all_ancs[:k]]
            y_ref = route(h_ref, torch.stack(anc_refs, -2))
            ref_g = torch.autograd.grad(y_ref, (h_ref, route.query, route.identity_logit, *anc_refs),
                                        dy_dr.unsqueeze(0))
            compare_tiles((y_dr, y_ref.squeeze(0)), (dh_dr, ref_g[0].squeeze(0)),
                          (part_q.sum(0), ref_g[1]), (part_id.sum(0), ref_g[2]))
            for idx in range(k):
                compare_tiles((das[idx], ref_g[3 + idx].squeeze(0)))

    # Coalesced 2D-tiled _transpose_cast_bf16 with non-multiple-of-32 dims
    src_tc = torch.randn(5, 71, 83, dtype=torch.float32)
    dst_tc = torch.empty(5, 83, 71, dtype=torch.bfloat16)
    tl.run("_transpose_cast_bf16", (tl.cdiv(71, 32), tl.cdiv(83, 32), 5),
           src_tc, dst_tc, 5, 71, 83, 32, 32)
    check(torch.equal(dst_tc, src_tc.transpose(1, 2).to(torch.bfloat16)), "_transpose_cast_bf16 mismatch")

    h_sq = torch.randn(137, requires_grad=True)
    h_relu_t, act_t = torch.empty_like(h_sq), torch.empty_like(h_sq)
    tl.run("_relu_sq_fwd", (tl.cdiv(137, 64),), h_sq.detach(), h_relu_t, act_t, 137, 64)
    d_act_t = torch.randn_like(h_sq) * 0.1
    act_b, dh_t = torch.empty_like(h_sq), torch.empty_like(h_sq)
    tl.run("_relu_sq_bwd", (tl.cdiv(137, 64),), h_relu_t, d_act_t, act_b, dh_t, 137, 64)
    act_ref = F.relu(h_sq).square()
    dh_ref = torch.autograd.grad(act_ref, h_sq, d_act_t)[0]
    compare_tiles((h_relu_t, F.relu(h_sq.detach())), (act_t, act_ref), (act_b, act_ref), (dh_t, dh_ref))

    for b_c, t, d in ((2, 35, 83), (4, 35, 145)):
        n = b_c * t
        x = torch.randn(b_c, t, d)
        conv = CanonConv(SimpleNamespace(d=d, blackwell_triton=False))
        w = conv.weight.detach()
        w.normal_(0, 0.2)
        rel = (torch.arange(t).repeat(b_c, 1) % 8).contiguous()
        rel[1, 0] = 9  # batch boundary must still be zero-padded
        y, dy, dx = torch.empty_like(x), torch.randn_like(x) * 0.1, torch.empty_like(x)
        tl.run("_canon_fwd", (tl.cdiv(n, 64), tl.cdiv(d, 128)), x, w, rel, y, n, t, d, 64, 128)
        part = torch.empty(tl.cdiv(n, 64), 4, d)
        tl.run("_canon_bwd", (len(part), tl.cdiv(d, 64)), x, w, rel, dy, dx, part, n, t, d, 64, 64)
        ref = conv(x.requires_grad_(), rel)
        ref_x, ref_w = torch.autograd.grad(ref, (x, conv.weight), dy)
        compare_tiles((y, ref), (dx, ref_x), (part.sum(0), ref_w))

    for m, n, bm_col, bn_col, bm_row, block in (
        (523, 16, 512, 16, 64, 16),
        (273, 67, 256, 32, 16, 128),
    ):
        x = torch.randn(m, n)
        x[0] = 0
        x[:, 2] = 0
        part = torch.empty(tl.cdiv(m, bm_col), n)
        tl.run("_sink_columns", (len(part), tl.cdiv(n, bn_col)), x, part, m, n, bm_col, bn_col)
        y = torch.empty_like(x)
        tl.run("_sink_rows", (tl.cdiv(m, bm_row),), x, part.sum(0).sqrt(), y, m, n, bm_row, block, 1e-20)
        ref = x / (x.norm(dim=0) + 1e-20)
        compare_tiles((y, ref / (ref.norm(dim=1, keepdim=True) + 1e-20)))

    sizes = (0, 1, 63, 64, 65, 0, 129)
    e, k, n, m = len(sizes), 48, 80, sum(sizes)
    counts = torch.tensor(sizes)
    ends, tiles = counts.cumsum(0, dtype=torch.int32), ops._tile_ends(counts)
    x, w, dy = torch.randn(m, k) * 0.1, torch.randn(e, n, k) * 0.1, torch.randn(m, n) * 0.1
    y, dx, dw = torch.empty_like(dy), torch.empty_like(x), torch.empty_like(w)
    for a, b, trans in ((x, y, False), (dy, dx, True)):
        grid = ((m + e * 63) // 64, tl.cdiv(b.size(-1), 128))
        tl.run("_group_mm", grid, a, w, ends, tiles, b, None, None, False,
               e, 8, a.size(1), b.size(1), trans, 64, 128, 64)
    tl.run("_group_dw", (tl.cdiv(n, 64), tl.cdiv(k, 64), e), x, dy, ends, dw, k, n, 64, 64, 64)
    ref = torch.cat([F.linear(a, b) for a, b in zip(x.requires_grad_().split(sizes),
                                                   w.requires_grad_(), strict=True)])
    ref_dx, ref_dw = torch.autograd.grad(ref, (x, w), dy)
    compare_tiles((y, ref), (dx, ref_dx), (dw, ref_dw))
    qx, sx = ops._quantize(x.detach(), True)
    qw, sw = ops._quantize(w.detach(), True)
    fp8_y = torch.empty_like(y)
    grid = ((m + e * 63) // 64, tl.cdiv(n, 128))
    tl.run("_group_mm", grid, qx.float(), qw.float(), ends, tiles, fp8_y, sx, sw, True,
           e, 8, k, n, False, 64, 128, 64)
    decoded = torch.cat([F.linear(a, b) for a, b in zip((qx.float() * sx).split(sizes),
                                                       qw.float() * sw, strict=True)])
    compare_tiles((fp8_y, decoded))
    check(len(tl.used) == 20, f"missing tile coverage: got {len(tl.used)} ({sorted(tl.used)})")
    return dict(launches=sorted(tl.used), max_abs=worst)


class _Launch:
    def __init__(self, emulator, name):
        self.emulator, self.name = emulator, name

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.emulator.run(self.name, grid, *args, **kwargs)
        return launch


def _interpret(fn, emulator):
    scope = dict(fn.__globals__)
    scope.update({name: _Launch(emulator, name) for name in emulator.scope if name.endswith("_kernel")})
    scope["triton"] = emulator
    executable = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__)
    executable.__kwdefaults__ = fn.__kwdefaults__
    return executable


@torch.no_grad()
def flash_tile_audit():
    torch.random.default_generator.manual_seed(5644)
    tl = _TorchTiles()
    forward = _interpret(flash._triton_copydoc_forward, tl)
    backward = _interpret(flash._triton_copydoc_backward, tl)
    ce = _interpret(flash._ce_mix_chunk_inplace_triton, tl)
    b, heads, t, d = 2, 2, 77, 32
    x = torch.randint(8, 15, (b, t))
    x[0, [0, 3, 5, 6, 39, 68]] = 0
    x[1, [0, 1, 21, 64, 65, 75, 76]] = 0
    y = torch.randint(8, 15, (b, t))
    y[:, ::13] = -100
    docs, _, a, p = document_layout(x, 128)
    start, end = flash.compute_doc_bounds(docs)
    q, k, v = (0.4*torch.randn(b, heads, t, d) for _ in range(3))
    scale = torch.tensor([0.2, 0.3])
    beta1, beta2, credit = torch.tensor([1.5, 0.25]), torch.tensor([2., 0.25]), torch.tensor([.6, .2])
    rec, bias = (torch.randn(b, heads, t)*.2 for _ in range(2))
    args = q, k, v, scale, beta1, beta2, credit, rec, bias, x, p, x, p, a, docs, start
    flags = dict(bos_id=0, missing_id=128, use_witness=True, block_m=32, block_n=32)
    expected = flash._tiled_copydoc_forward_torch(*args, y, **flags)
    actual = forward(*args, y, **flags)
    max_forward = max(difference(expected[key], actual[key]) for key in ("ctx", "mass", "peak", "sharp", "lift"))
    check(torch.equal(expected["present"], actual["present"]), "Bad FlashCopyDoc legal mask")
    incoming = tuple(torch.randn_like(expected[key])*.02 for key in ("ctx", "peak", "sharp", "lift", "mass"))

    def saved(output):
        return tuple(output[key] for key in ("L0", "L1", "n_legal", "R_t", "raw_lift", "ctx",
                                             "peak", "mass", "present", "argmax_idx", "max_cnt"))

    reference = flash._tiled_copydoc_backward_torch(*incoming, *args, y, *saved(expected), **flags)
    grads = backward(*incoming, *args, end, y, *saved(actual), **flags)
    max_backward = max(difference(grads[k], reference[k]) for k in reference)
    ce_max = 0.
    for dual in (False, True):
        base = torch.randn(17, 137)
        ref_buf, buf = base.clone(), base.clone()
        labels = torch.randint(0, 137, (17,))
        labels[::4] = -100
        mass = torch.rand(17)
        mass[::2] = 0.
        ptr = (torch.randn(17), torch.rand(17) > .3, mass, torch.tensor(-.35))
        if not dual:
            ptr = (None,)*4
        ce_args = labels, *ptr, torch.tensor(.2), torch.tensor(.05), torch.tensor(.12)
        ce_opts = dict(z_loss=1e-4, compute_grad=True)
        reference = flash._ce_mix_chunk_inplace_torch(ref_buf, *ce_args, **ce_opts)
        result = ce(buf, *ce_args, **ce_opts, per_token_weights=False, block_v=64)
        ce_max = max(ce_max, difference(ref_buf, buf),
                     *(difference(result[k], v) for k, v in reference.items() if v is not None))
    check(len(tl.used) == 6, "Missing Flash or fused CE tile")
    return dict(launches=sorted(tl.used), max_forward=max_forward, max_backward=max_backward,
                max_ce=ce_max)

