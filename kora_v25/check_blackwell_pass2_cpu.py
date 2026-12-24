"""Offline pass-2 checks. This entry point needs only a CPU build of PyTorch."""

from __future__ import annotations

import ast
import copy
import gc
import inspect
import itertools
import os
import re
from pathlib import Path
import sys
import time
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

# Set visibility before importing torch or any project module.
for _name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[_name] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
sys.dont_write_bytecode = True

import torch
import torch.nn.functional as F

import blackwell_triton_ops as ops
import v11_core
import v11_dispatch
import v11_frontier
import v11_models
import v11_semantic
import v25_arms
import v25_optim
import v25_pilot

ROOT = Path(__file__).resolve().parent
ARMS = ("F0_KoraV2_Freeze", "G1_FineMoE18x384", "GHN_DreamStack")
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


def optimizer_case(arm):
    start = time.perf_counter()
    ref = v25_arms.build_v25_model(arm)
    model = copy.deepcopy(ref)
    base = v25_optim.build_v25_optimizer(ref)
    opt = ops.build_pass2_optimizer(model, compile_kernels=False, triton_sinkhorn=True)
    check(opt.clean_sinkhorn == ("h1" in model.v25_flags), "H1 flag")
    check(not opt.sinkhorn.use_triton, "CPU must select the reference Sinkhorn")
    check(v25_optim.summarize_optimizer(ref, base) == v25_optim.summarize_optimizer(model, opt),
          "changed optimizer partition")
    check(len(opt.muon.batches) <= 5, "too many polar batches")
    if arm == ARMS[-1]:
        check({"h1", "h2"} <= model.v25_flags, "missing GHN optimizer flags")
        check(model.pointer.q.weight in set(p for g in opt.muon.param_groups for p in g["params"]),
              "H2 did not claim pointer projections")
    print(f"{arm} groups={len(base.muon.param_groups)} polar={opt.muon.batch_shapes()}", flush=True)
    rng = torch.Generator(device="cpu").manual_seed(8501)
    worst = {"param": 0.0, "momentum": 0.0, "ema": 0.0}
    named = list(zip(ref.named_parameters(), model.named_parameters(), strict=True))
    for step, factor in enumerate((1.0, 0.37), 1):
        for (name, p), (other, q) in named:
            check(name == other, "parameter order changed")
            grad = torch.randn(p.shape, generator=rng) * 0.01
            if name == "emb.weight" or name.startswith("memory.tables."):
                grad[::(step + 1)] = 0  # H1 must gate stale momentum, too.
            if name.endswith("experts.up"):
                grad[0] = 0
            if name.endswith(".kv.weight") and step == 1:
                grad[:model.c.head] = 0
            p.grad = q.grad = grad
        for optim in (base, opt):
            for group in optim.param_groups:
                group["lr"] = factor * 4e-4 * group["mult"]
            optim.step()
        for (name, p), (_, q) in named:
            try:
                worst["param"] = max(worst["param"], difference(p, q))
                for part in ("muon", "sinkhorn"):
                    a = base.parts[part].state.get(p, {})
                    b = opt.parts[part].state.get(q, {})
                    check(a.keys() == b.keys(), "state keys")
                    if a:
                        check(a["step"] == b["step"] == step, "step mismatch")
                        for key, label in (("momentum_buffer", "momentum"), ("row_ema", "ema")):
                            if key in a:
                                worst[label] = max(worst[label], difference(a[key], b[key]))
            except AssertionError as exc:
                raise AssertionError(f"{arm} step {step}, {name}: {exc}") from exc
        base.zero_grad()
        opt.zero_grad()
    print(f"  steps=2 params={sum(p.numel() for p in model.parameters()):,} "
          f"max_param_diff={worst['param']:.9g} max_momentum_diff={worst['momentum']:.9g} "
          f"max_ema_diff={worst['ema']:.9g} ({time.perf_counter() - start:.1f}s)", flush=True)


def syntax_audit():
    files = ("blackwell_triton_ops.py", "bench_blackwell_pass2.py", Path(__file__).name)
    kernels = []
    for name in files:
        path = ROOT / name
        raw = path.read_bytes()
        source = raw.decode("ascii")
        check(not re.search(r"\b[A-Za-z]:[\\/]", source), f"absolute drive path in {name}")
        tree = ast.parse(source, filename=name)
        compile(tree, name, "exec")
        for stmt in tree.body:
            if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "HAS_TRITON":
                for node in stmt.body:
                    check(isinstance(node, ast.FunctionDef), "unexpected kernel definition")
                    check([ast.unparse(d) for d in node.decorator_list] == ["triton.jit"], "JIT guard")
                    kernels.append(node.name)
    check(set(kernels) == {"_sink_columns", "_sink_rows", "_hc_dot", "_hc_read_fwd",
                           "_hc_read_bwd", "_hc_proj_grad", "_hc_write_fwd", "_hc_write_bwd",
                           "_canon_fwd", "_canon_bwd", "_group_mm", "_group_dw"}, "missing kernel")
    print(f"Syntax/AST: {len(files)} ASCII files, {len(kernels)} guarded JIT definitions, "
          f"HAS_TRITON={ops.HAS_TRITON} (no accelerator execution)")


def frontier_audit():
    torch.random.default_generator.manual_seed(8503)
    worst = dict(hc_forward=0.0, hc_dx=0.0, hc_dw=0.0, hc_delta=0.0,
                 canon_forward=0.0, canon_dx=0.0, canon_dw=0.0)
    original = (v11_frontier.HyperConnection.forward, v11_frontier.HyperConnection.write,
                v11_frontier.CanonConv.forward)
    for t, d in ((1, 7), (2, 31), (13, 64), (17, 512), (9, 768)):
        hc = v11_frontier.HyperConnection(d)
        canon = v11_frontier.CanonConv(d)
        with torch.no_grad():
            canon.weight.normal_(0, 0.3)
        x = torch.randn(2, t, 2, d * 2)[..., ::2].requires_grad_()
        ids = torch.randint(0, 512, (2, t))
        ids[0, ::4] = v11_core.BOS
        ids[1, 1:3] = v11_core.BOS
        ids[1, -1] = v11_core.BOS
        rel, _ = v11_core.masks(ids, None, None)
        for amp in (False, True):
            dtype = torch.bfloat16 if amp else torch.float32
            delta = torch.randn(2, t, d, dtype=dtype, requires_grad=True)
            with torch.autocast("cpu", enabled=amp, dtype=torch.bfloat16):
                y, ctrl = hc(x)
                z = hc.write(x, ctrl, delta)
                with ops.fused_frontier_context():
                    fy, fc = hc(x)
                    fz = hc.write(x, fc, delta)
            for a, b in zip((y, z, *ctrl), (fy, fz, *fc), strict=True):
                worst["hc_forward"] = max(worst["hc_forward"], difference(a, b))
            grad = torch.randn_like(y), torch.randn_like(z)
            args = x, hc.proj.weight, delta
            ref = torch.autograd.grad((y, z), args, grad)
            got = torch.autograd.grad((fy, fz), args, grad)
            for key, a, b in zip(("hc_dx", "hc_dw", "hc_delta"), ref, got, strict=True):
                worst[key] = max(worst[key], difference(a, b))
        a = torch.randn(2, t, d * 2)[..., ::2].requires_grad_()
        ref = canon(a, rel)
        with ops.fused_frontier_context():
            got = canon(a, rel)
        grad = torch.randn_like(ref)
        ref_g = torch.autograd.grad(ref, (a, canon.weight), grad)
        got_g = torch.autograd.grad(got, (a, canon.weight), grad)
        for key, left, right in zip(("canon_forward", "canon_dx", "canon_dw"),
                                    (ref, *ref_g), (got, *got_g), strict=True):
            worst[key] = max(worst[key], difference(left, right))
        bos = rel == 0
        check(torch.equal(got[bos], a[bos] * canon.weight[0]), "cross-BOS leakage")
    check(original == (v11_frontier.HyperConnection.forward, v11_frontier.HyperConnection.write,
                       v11_frontier.CanonConv.forward), "frontier methods escaped the context")
    print("Frontier max abs:", " ".join(f"{k}={v:.9g}" for k, v in worst.items()))


def _group_oracle(a, w, *, offs):
    check(offs.dtype == torch.int32 and w.stride(1) == 1, "wrong grouped ABI")
    first = 0
    pieces = []
    for e, last in enumerate(offs.tolist()):
        check(last > first and last % 16 == 0, "alignment or empty expert error")
        pieces.append(a[first:last] @ w[e])
        first = last
    # Deliberately poison the unallocated tail. No valid token or gradient
    # should consume it, including in the activation between projections.
    pieces.append(a.new_full((len(a) - first, w.size(-1)), float("nan")))
    return torch.cat(pieces)


def dispatch_audit():
    torch.random.default_generator.manual_seed(7337)
    worst = 0.0
    for gated in (False, True):
        for sizes in ((0, 1, 15, 16, 17, 0), (0, 67, 67, 0, 0, 0), (23, 23, 22, 22, 22, 22)):
            counts = torch.tensor(sizes)
            which = torch.arange(len(sizes)).repeat_interleave(counts)
            rank = torch.arange(len(which)) - (counts.cumsum(0) - counts)[which]
            x = torch.randn(sum(sizes), 16, requires_grad=True)
            up = (torch.randn(len(sizes), 64 if gated else 32, 16) / 4).requires_grad_()
            down = (torch.randn(len(sizes), 16, 32) / 6).requires_grad_()
            inputs = x, which, rank, counts, up, down
            parts = []
            for part, u, v in zip(x.split(sizes), up, down, strict=True):
                a = F.linear(part, u)
                if gated:
                    gate, value = a.chunk(2, -1)
                    h = F.silu(gate) * value
                else:
                    h = F.relu(a).square()
                parts.append(F.linear(h, v))
            ref = torch.cat(parts)
            grad = torch.randn_like(ref) * 0.1
            targets = x, up, down
            expected = (ref, *torch.autograd.grad(ref, targets, grad))
            report = ops.qualify_grouped("cpu", len(sizes), 16, 32, 2, 67, gated=gated, fp8=True)
            check(report.path == "cpu_reference" and not report.cases, "CPU qualified for native FP8")
            with ops.cuda_graph_safe_context(qualification=report):
                candidates = [v11_dispatch.grouped_rows(*inputs)[0],
                              v11_dispatch.grouped_rows(*inputs, kernel=_group_oracle)[0]]
            for y in candidates:
                result = (y, *torch.autograd.grad(y, targets, grad))
                for a, b in zip(result, expected, strict=True):
                    worst = max(worst, difference(a, b))
                for dw in result[2:]:
                    check(not bool(dw[counts == 0].count_nonzero()), "empty expert received gradients")
    print(f"Dropless MoE: uneven/collapsed/balanced, ReLU2/SwiGLU, max abs Y/dX/dUp/dDown={worst:.9g}")


def graph_audit():
    # Keep line numbers tied to the installed sources, not to an error string.
    def sites(module, name):
        tree = ast.parse(inspect.getsource(module))
        return sorted(node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Attribute) and node.func.attr == name)

    lines, first = inspect.getsourcelines(v11_dispatch.grouped_rows)
    calls = [first + i for i, line in enumerate(lines) if "kernel(" in line]
    check(len(calls) == 2 and any("F.grouped_mm" in line for line in lines), "changed native dispatch")
    check(not sites(v11_frontier, "item") and not sites(v11_semantic, "item"), "new scalar read")
    print(f"Capture audit: v11_dispatch.py:{calls} -> F.grouped_mm -> "
          "PyTorch 2.14.1+cu130 sm_120 GroupedMMUtils.h fallback offs.cpu()")
    print(f"  separate new_tensor sites: v11_dispatch.py:{sites(v11_dispatch, 'new_tensor')}, "
          f"v25_arms.py:{sites(v25_arms, 'new_tensor')} (outside grouped dispatch)")
    for fn in (ops._graph_grouped_rows, ops._safe_padded_k, ops._safe_tiled, ops._device_product,
               ops._device_gradients, ops._tile_ends, ops._packed_rows, ops.fp8_grouped_rows,
               v25_pilot.training_graph_v25, v11_core.FlexDocuments.attend):
        body = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for call in ast.walk(body):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                check(call.func.attr not in {"cpu", "item", "tolist", "new_tensor", "tensor", "numpy"},
                      f"host construction or sync in {fn.__name__}")
    backup = (v11_dispatch.padded_rows, v11_dispatch.tiled_rows,
              v11_dispatch.grouped_rows, v25_arms._padded_rows_k)
    cfg = v11_models.Config(context=16, d=64, heads=4, kv=2, ff=128, bi=128, tri=128,
                            mem=8, sem_heads=2, sem_side=8, sem_key=8, sem_value=8)
    model = v11_models.Model("E4_MoE_NoMTP", cfg).train()
    model.configure_dispatch("tiled")
    x = torch.randint(0, 1000, (2, 16))
    x[:, 0] = x[0, 4] = x[1, 7] = v11_core.BOS
    y = torch.randint(0, 1000, x.shape)
    y[:, 2] = -100
    draws = (torch.rand(2, 1, 1), torch.rand(x.shape))
    step = v25_pilot.training_graph_v25(model)
    ref = step(x, y, v11_core.masks(x, None, None), draws)
    graphs = []

    def inspect_graph(gm, _):
        for module in gm.modules():
            if isinstance(module, torch.fx.GraphModule):
                for node in module.graph.nodes:
                    if node.op not in ("call_function", "call_method"):
                        continue
                    target = str(node.target)
                    check(target not in ("new_tensor", "item", "cpu", "tolist")
                          and "_local_scalar_dense" not in target, f"host op {target}")
        graphs.append(len(list(gm.graph.nodes)))
        return gm.forward

    with ops.cuda_graph_safe_context(model) as stage:
        # Exercise real CPU BlockMask construction and the document closure,
        # independently of backend support for differentiating Flex on CPU.
        model.pack_documents = v11_core.flex_builder(backend="eager", window=5)
        _, _, (rel, allowed), _ = stage.prepare(x, y, draws)
        check(torch.equal(allowed.docs, (x == v11_core.BOS).cumsum(1, dtype=torch.int32)), "docs")
        check(torch.equal(rel, v11_core.masks(x, None, None)[0]), "relative positions")
        i = torch.arange(x.size(1))
        b = torch.arange(len(x))[:, None, None]
        expected = v11_core.document_mask(allowed.docs)
        for mask, truth in ((allowed, expected), (allowed.local, expected & (i[:, None] - i < 5))):
            check(torch.equal(mask.block.mask_mod(b, 0, i[:, None], i), truth), "incorrect Flex mask")
        model.pack_documents = None
        with ops.fused_frontier_context():
            args = stage.prepare(x, y, draws)
            compiled = torch.compile(step, fullgraph=True, dynamic=False, backend=inspect_graph)
            got = compiled(*args)
            difference(got[0], ref[0])
            difference(got[2], ref[2])
            difference(got[3], ref[3])
            for key, slots in ref[1].items():
                check(torch.equal(got[1][key], slots), "changed semantic addresses")
            got[0].backward()
            grads = model.layers[0].q.weight.grad, model.layers[2].experts.up.grad
            check(all(bool(torch.isfinite(g).all()) for g in grads), "bad compiled gradient")
            import bench_blackwell_pass2 as bench
            sample = bench._gradient_sample(model)
            row = dict(_samples=[sample], losses=[float(got[0].detach())], grad_norms=[1.0], tok_s=1.0)
            bench.compare(row, row, False)
            check(row["min_grad_cosine"] > 0.999999 and row["parity_ok"], "gradient comparison")
            other = x.clone()
            other[:, 10] = v11_core.BOS
            changed = compiled(*stage.prepare(other, y, draws))
            check(torch.isfinite(changed[0]) and changed[0] != got[0], "stale graph inputs")
    check(len(graphs) == 1, f"expected one CPU graph, got {graphs}")
    check(backup == (v11_dispatch.padded_rows, v11_dispatch.tiled_rows, v11_dispatch.grouped_rows,
                     v25_arms._padded_rows_k), "graph patch escaped")
    print(f"  CPU fullgraph: {graphs[0]} FX nodes, 2 inputs, finite backward, "
          "Flex global/local masks and scope restoration OK. CUDA capture untested.")


def fp8_audit():
    torch.random.default_generator.manual_seed(12739)
    model = torch.nn.Module()
    layer = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer])
    layer.q = v11_core.Linear(96, 64, bias=False)
    layer.kv = v11_core.Linear(96, 63, bias=False)  # intentionally unaligned
    layer.router = v11_core.Linear(96, 16, bias=False)
    params = list(model.parameters())
    x = torch.randn(128, 96, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref = layer.q(x)
    dy = torch.randn_like(ref)
    expected = torch.autograd.grad(ref, (x, layer.q.weight), dy)
    for recipe in ("tensorwise", "rowwise"):
        info = ops.apply_blackwell_fp8_v2(model, recipe)
        check(info["converted_layers"] == ["layers.0.q"] and not info["active_cuda"], "FP8 filter")
        check(all(p is q for p, q in zip(params, model.parameters(), strict=True)), "replaced masters")
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = layer.q(x)
        difference(y, ref)
        got = torch.autograd.grad(y, (x, layer.q.weight), dy)
        for a, b in zip(expected, got, strict=True):
            difference(a, b)
    # The CPU 2.8 primitive only accepts scalar scales. Exercise both true
    # FP8 quantizations via the tensorwise and outer-rescale paths.
    for mode in ("tensorwise", "rowwise_outer"):
        def product(a, w):
            return ops._FP8Product.apply(a.bfloat16(), w.bfloat16(), mode)

        if not hasattr(torch, "_scaled_mm"):
            print(f"  CPU _scaled_mm absent, skipped optional {mode} arithmetic")
            continue
        try:
            fn = torch.compile(product, backend="eager", dynamic=False, fullgraph=True)
            out = fn(x, layer.q.weight)
            actual = (out, *torch.autograd.grad(out, (x, layer.q.weight), dy))
        except NotImplementedError:
            print(f"  CPU _scaled_mm not implemented, skipped optional {mode} arithmetic")
            continue
        err = ops._check_products(actual, (ref, *expected), 0.09)
        print(f"FP8 {mode} CPU scaled_mm Y/dX/dW relative L2={tuple(round(e, 6) for e in err)}")
    q, s = ops._quantize(torch.zeros(3, 5), True)
    check(bool((q.float() == 0).all() and (s > 0).all()), "zero row quantization")

    # A strict CPU ABI stand-in checks scale ranks, layout and call order.
    # This never yields a CUDA qualification.
    marker = object()

    def scaled(a, b, sa, ra, sb, rb, *, offs, output_dtype):
        check(ra is marker and rb is marker and output_dtype == torch.bfloat16, "recipe or output")
        check(a.dtype == b.dtype == torch.float8_e4m3fn, "wrong FP8 operands")
        check(sa.shape == (len(a),) and sb.shape == (len(b), b.size(-1)), "scale layout")
        check(sa.dtype == sb.dtype == torch.float32 and b.stride(-2) == 1, "FP8 ABI")
        return _group_oracle(a.float() * sa[:, None], b.float() * sb[:, None, :], offs=offs).bfloat16()

    ends = torch.tensor([16, 48, 64], dtype=torch.int32)
    a = torch.randn(80, 32).bfloat16()
    b = torch.randn(3, 16, 32).bfloat16()
    with (patch.object(F, "ScalingType", SimpleNamespace(RowWise=marker), create=True),
          patch.object(F, "scaled_grouped_mm", scaled, create=True)):
        got = ops._native_scaled(a, b, ends)[:64]
    ref = _group_oracle(a, b.mT, offs=ends)[:64]
    ops._check_products((got,), (ref,), 0.09)
    print("FP8 CPU fallback/FP32 master identity, autocast, scale layout and grouped ABI OK")


def partial_optimizer_audit():
    """Small rectangular, split, frozen and resumable optimizer fixtures."""
    torch.random.default_generator.manual_seed(8513)
    ps = [torch.nn.Parameter(torch.randn(*shape) * 0.03) for shape in
          ((12, 16), (12, 16), (12, 16), (3, 17, 7), (15, 11), (11, 12), (16, 16), (8, 16), (7, 9))]
    qs = [torch.nn.Parameter(p.detach().clone()) for p in ps]

    def groups(params):
        return [dict(params=params[:3], split=((2, 4, 16), (1, 4, 16)), normuon=True,
                     cwd=True, lr=0.01)] + [
            dict(params=[p], normuon=i % 3 != 1, cwd=i % 2 == 0, lr=0.002 + i * 0.001)
            for i, p in enumerate(params[3:])
        ]

    ref = v25_optim.v11_optim.Muon(groups(ps))
    opt = ops.ConsolidatedFastMuon(groups(qs), compile_kernels=False)
    opt._run = torch.compile(ops._bucket_step, backend="eager", fullgraph=True, dynamic=False)
    for i in range(3):
        for j, (p, q) in enumerate(zip(ps, qs, strict=True)):
            p.grad = q.grad = None if j == i else torch.randn_like(p)
        ref.step()
        opt.step()
        for p, q in zip(ps, qs, strict=True):
            difference(p, q)
            a, b = ref.state.get(p, {}), opt.state.get(q, {})
            check(a.keys() == b.keys() and a.get("step") == b.get("step"), "partial state")
            for key in ("momentum_buffer", "row_ema"):
                if key in a:
                    difference(a[key], b[key])
        if i == 1:
            opt.load_state_dict(copy.deepcopy(ref.state_dict()))
    # Exercise the fused Nesterov branch too, independent of the CPU foreach
    # epilogue above. Mix wide/tall matrices and pad both axes in this call.
    parts, expected = [], []
    for copies, r, c in ((2, 9, 17), (3, 13, 7), (1, 16, 11)):
        w, g, mom = (torch.randn(copies, r, c) * 0.02 for _ in range(3))
        ema = torch.rand(copies, r, 1) * 0.01
        lr = torch.tensor(0.013)
        parts.append(((w,), (g,), (mom,), (ema,), lr, 0.95, 0.03, True))
        buf = mom.lerp(g, 1.0 - 0.95)
        polar = v25_optim.v11_optim.polar5(g.lerp(buf, 0.95))
        new_ema = ema.clone()
        u = v25_optim.v11_optim.normalize_rows(polar, new_ema)
        target = w - lr * 0.03 * torch.where(w * u > 0, w, 0.0) - lr * u
        expected.append((target, buf, new_ema))
    got = opt._run((16, 32), tuple(parts))
    for group, target in zip(got, expected, strict=True):
        for a, b in zip(group, target, strict=True):
            difference(a, b)
    print("NorMuon partial gradients, split KV, checkpoint restore, fused Nesterov fullgraph OK")


class _Address:
    """An element offset into a contiguous CPU tensor, with checked bounds."""

    def __init__(self, base, offset=0):
        self.base, self.offset = base, offset

    def __add__(self, offset):
        return _Address(self.base, self.offset + offset)

    def __sub__(self, offset):
        return _Address(self.base, self.offset - offset)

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
    def dot(a, b, acc):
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
        self.scope = {"tl": self}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), "<CPU tiles>", "exec"), self.scope)
        self.used = set()

    def run(self, name, grid, *args):
        tensors = [t for t in args if torch.is_tensor(t)]
        check(all(t.device.type == "cpu" and t.is_contiguous() for t in tensors), "invalid tile storage")
        packed = tuple(_Address(t.view(-1)) if torch.is_tensor(t) else t for t in args)
        for self.ids in itertools.product(*(range(size) for size in grid)):
            self.scope[name](*packed)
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
        hc = v11_frontier.HyperConnection(d)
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
    conv = v11_frontier.CanonConv(d)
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
    print(f"CPU tile math: 11 kernel bodies plus HC helper, bounds checked, max abs={worst:.9g}")


def benchmark_audit():
    import bench_blackwell_pass2 as bench

    config = bench.ProductionConfig()
    info = bench.census(config)
    check((info["stored_params"], info["active_params"]) == (510417178, 160061722), "census drift")
    check((info["layers"], info["d"], info["heads"], info["kv"], info["global_layers"],
           info["experts"], info["width"], info["top_k"], info["batch"], info["context"],
           info["vocab"]) == (14, 768, 12, 4, 14, 24, 576, 2, 16, 4096, 32768), "shape drift")
    check(bench.census()["muon_batches"] == info["muon_batches"] == 5, "polar batch count")
    check(len(bench.ARENA) == 7 and len(bench.PRODUCTION) == 4, "incomplete mode matrix")
    check(bench.main(["--dry-run"]) == 0, "CLI dry run")
    for c, b, valid in ((v11_models.Config(), 12, 12 * 1022), (config, 16, 16 * 4096)):
        packets, count = bench.make_inputs(c, b, 2, torch.device("cpu"))
        other, _ = bench.make_inputs(c, b, 2, torch.device("cpu"))
        check(count == valid and torch.equal(packets[1][0], other[1][0])
              and torch.equal(packets[0][2][1], other[0][2][1]), "unpaired benchmark inputs")
    previous = v11_core.V, v11_core.BOS, v11_core.MISSING, v11_models.BOS, v11_models.V
    with bench.production_context(config):
        # Real full-size model and a short sequence. Exercise checkpointed
        # blocks, two BOS markers and a token equal to the old arena BOS.
        model = bench.build_model(config).train()
        x = torch.tensor([[32768, 0, 5, 32768, 16384, 99, 2, 32767]])
        y = torch.tensor([[0, 5, -100, 16384, 99, 2, 32767, 20000]])
        with ops.cuda_graph_safe_context(model) as stage, ops.fused_frontier_context():
            args = stage.prepare(x, y)
            check(args[2][0].tolist() == [[0, 1, 2, 0, 1, 2, 3, 4]], "wider BOS handling")
            step = torch.compile(v25_pilot.training_graph_v25(model), backend="eager",
                                 fullgraph=True, dynamic=False)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss, _, _, routes = step(*args)
            targets = (model.layers[0].q.weight, model.layers[-1].experts.up,
                       model.layers[-1].experts.down, model.layers[10].canon[0].weight,
                       model.layers[-1].hc[0].proj.weight)
            grads = torch.autograd.grad(loss, targets)
            check(bool(torch.isfinite(loss)) and all(bool(torch.isfinite(g).all() and g.norm() > 0)
                                                       for g in grads), "bad production smoke gradient")
            check(routes.shape == (12, 31) and bool((routes[:, :24].sum(1) == 14).all()),
                  "dropped assignments")
            print(f"Production CPU BF16 B1x8: loss={float(loss.detach()):.7f}, "
                  "5 finite nonzero gradients, all 12 expert sites accounted for")
    check(previous == (v11_core.V, v11_core.BOS, v11_core.MISSING, v11_models.BOS, v11_models.V),
          "vocabulary adapter escaped")


def main():
    start = time.perf_counter()
    torch.set_num_threads(min(3, torch.get_num_threads()))
    torch.random.default_generator.manual_seed(8503)
    print(f"CPU-only checks: torch={torch.__version__}, threads={torch.get_num_threads()}")
    syntax_audit()
    frontier_audit()
    dispatch_audit()
    tile_audit()
    fp8_audit()
    partial_optimizer_audit()
    graph_audit()
    gc.collect()
    for arm in ARMS:
        optimizer_case(arm)
        gc.collect()
    benchmark_audit()
    print(f"PASS CPU audits in {time.perf_counter() - start:.1f}s. "
          "No CUDA/ROCm execution, Triton compilation or GPU performance measurements.")


if __name__ == "__main__":
    main()
