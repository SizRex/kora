"""CPU-only bounded-address interpretation of the bundled Triton tile equations.

This checks indexing, masked tails and derivatives. It cannot certify GPU lowering,
race behavior, performance or graph capture.
"""

import ast
import itertools
from pathlib import Path
from types import FunctionType, SimpleNamespace

import torch
import torch.nn.functional as F

import blackwell_flash_copydoc_ce as flash
import blackwell_triton_ops as ops
from model_510m import CanonConv, MHC2, document_layout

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
        n = 7
        hc = MHC2(SimpleNamespace(d=d, blackwell_triton=False))
        w = hc.proj.weight.detach()
        x = torch.randn(n, 2, d)
        y, c, inv = torch.empty(n, d), torch.empty(4, n, 1), torch.empty(n)
        tl.run("_hc_read_fwd", (n,), x, w, y, c, inv, n, d, block, False)
        x.requires_grad_()
        read, control = hc(x)
        delta = torch.randn_like(y)
        out = torch.empty_like(x)
        tl.run("_hc_write_fwd", (n,), x.detach(), c[0], c[2], c[3], delta, out, d, block)
        written = hc.write(x, control, delta.requires_grad_())
        compare_tiles((y, read), (out, written))
        gy, gz = torch.randn_like(y) * 0.01, torch.randn_like(x) * 0.01
        dxw, dd = torch.empty_like(x), torch.empty_like(delta)
        dc = [torch.empty_like(c[0]) for _ in range(3)]
        tl.run("_hc_write_bwd", (n,), x.detach(), c[0], c[2], c[3], delta.detach(), gz,
               dxw, *dc, dd, d, block, False)
        dxr, dl = torch.empty_like(x), torch.empty(4, n)
        tl.run("_hc_read_bwd", (n,), x.detach(), w, c, inv, gy, *dc, dxr, dl, n, d, block, False)
        part = torch.empty(tl.cdiv(n, 4), 4, 2*d)
        tl.run("_hc_proj_grad", (len(part), tl.cdiv(2*d, 64)), x.detach(), inv, dl, part,
               n, 2*d, 4, 64, False)
        dx, dw, ddelta = torch.autograd.grad((read, written), (x, hc.proj.weight, delta), (gy, gz))
        compare_tiles((dxr + dxw, dx), (dd, ddelta), (part.sum(0), dw))

    n, t, d = 70, 35, 83
    x = torch.randn(2, t, d)
    conv = CanonConv(SimpleNamespace(d=d, blackwell_triton=False))
    w = conv.weight.detach()
    w.normal_(0, 0.2)
    rel = (torch.arange(t).repeat(2, 1) % 8).contiguous()
    rel[1, 0] = 9  # batch boundary must still be zero-padded
    y, dy, dx = torch.empty_like(x), torch.randn_like(x) * 0.1, torch.empty_like(x)
    tl.run("_canon_fwd", (tl.cdiv(n, 16), tl.cdiv(d, 128)), x, w, rel, y, n, t, d, 16, 128)
    part = torch.empty(tl.cdiv(n, 32), 4, d)
    tl.run("_canon_bwd", (len(part), tl.cdiv(d, 64)), x, w, rel, dy, dx, part, n, t, d, 32, 64)
    ref = conv(x.requires_grad_(), rel)
    ref_x, ref_w = torch.autograd.grad(ref, (x, conv.weight), dy)
    compare_tiles((y, ref), (dx, ref_x), (part.sum(0), ref_w))

    m, n = 273, 67
    x = torch.randn(m, n)
    x[0] = 0
    x[:, 2] = 0
    part = torch.empty(tl.cdiv(m, 256), n)
    tl.run("_sink_columns", (len(part), tl.cdiv(n, 32)), x, part, m, n, 256, 32)
    y = torch.empty_like(x)
    tl.run("_sink_rows", (m,), x, part.sum(0).sqrt(), y, n, 128, 1e-20)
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
    check(len(tl.used) == 11, "missing tile coverage")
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

