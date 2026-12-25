"""Local engine for the frozen MoE and dense training objectives.

A training step always consumes the complete logical batch. Only a successful
optimizer step commits expert load and shared semantic usage. No files in the
frozen reference or in the dataset cache are patched.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import math
from dataclasses import dataclass, replace
import sys
import types

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Options:
    rms: bool = True
    async_stats: bool = True
    dispatch: str = "tiled"
    tile: int = 256
    ce: str = "checkpoint"
    chunk: int = 1024
    depth: bool = False
    canon: bool = False
    hc: bool = False
    flash: bool = False
    native_depth: bool = False
    rope: bool = False
    polar: bool = False
    witness: bool = False
    bag: bool = False
    controls: bool = False
    pass2: bool = False
    turbo: bool = False
    symmetric: bool = False
    bridge: bool = False
    strip: int = 16
    window: bool = False
    window_rows: int = 16
    qkv: bool = False
    split_dz: bool = False
    routed_chunk: int = 0
    key_tile: int = 6144
    qkv_grad_rows: int = 0
    combine: bool = False
    interlayer: bool = False


def reference_options():
    # Match the one-line local RMSNorm patch, including synchronous reporting.
    return Options(async_stats=False)


def fast_options(micro_b=6, *, exact=False):
    if exact:
        # Keep the frozen Kora reduction and BMM shapes, including FP32
        # expert accumulation. Avoid checkpoint replay of the tied head.
        return Options(rms=False, dispatch="compact", tile=0, ce="direct", rope=True, polar=True)
    return replace(pass1_options(micro_b), pass2=True, turbo=True, bridge=True, chunk=2048,
                   dispatch="grouped", tile=64, symmetric=True, combine=True, qkv=True, window=True,
                   split_dz=True, routed_chunk=6144, qkv_grad_rows=2048 if micro_b == 6 else 6144,
                   interlayer=True)


def pass1_options(micro_b=6):
    return Options(dispatch="native", tile=512 if micro_b >= 6 else 256,
                   ce="hip", chunk=1024, depth=True, native_depth=True, rope=True,
                   flash=True, canon=True, hc=True, polar=True, controls=True, witness=True)


def select_options(requested, micro_b, *, exact=False):
    """Use the verified fast path by default only on the tested stack."""
    if requested is False:
        return reference_options()
    try:
        if (not torch.cuda.is_available() or torch.version.hip is None
                or not torch.__version__.startswith("2.9.1+rocm7.2.1")
                or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1100"):
            raise RuntimeError("fast ROCm settings are qualified for PyTorch 2.9.1+rocm7.2.1 on gfx1100")
        from rocm_kernels import module
        module()
    except (OSError, RuntimeError) as error:
        if requested or exact:
            raise
        print(f"Using the RMSNorm reference path: {error}", flush=True)
        return reference_options()
    return fast_options(micro_b, exact=exact)


def fused_norm(module, x):
    weight = module.weight
    if weight is not None and weight.dtype != x.dtype:
        weight = weight.to(x.dtype)
    return F.rms_norm(x, module.normalized_shape, weight, module.eps)


def for_model(model, options):
    """The sigmoid router uses the original Witness reduction order."""
    # The joint controls + Witness fusion left one F3 expert unused at the
    # last qualification step. Keeping Witness in PyTorch retains all routes
    # on the measured schedule without changing any routing parameter.
    if options.witness and options.controls and any(
            hasattr(layer.experts, "routed_scale") for layer in model.layers):
        return replace(options, witness=False)
    return options


def configure(model, options):
    """Changes the local instance only. Preserve all parameter names and dtypes."""
    if not model.emb.weight.is_cuda:
        return model
    options = for_model(model, options)
    if options.rms:
        for module in model.modules():
            if isinstance(module, nn.RMSNorm):
                module.forward = types.MethodType(fused_norm, module)
    if (options.canon or options.hc or options.ce == "hip" or options.rope or options.native_depth
            or options.polar or options.witness or options.dispatch == "native"):
        from rocm_kernels import module
        module()
        for layer in model.modules():
            if options.canon and type(layer).__name__ == "CanonConv":
                layer._window_rows = options.window_rows if options.window else 0
                layer.forward = types.MethodType(canon_forward, layer)
            if options.hc and type(layer).__name__ == "HyperConnection":
                layer.forward = types.MethodType(project_hc if options.controls else hc_forward, layer)
                layer.write = types.MethodType(hc_write, layer)
    if options.bridge and options.hc and model.c.d == 512:
        for layer in model.layers:
            # F4 supplies its own K/V Canon block. Never override that path.
            if (type(layer).__name__ != "FrontierBlock" or hasattr(layer, "canon_k")
                    or len(layer.hc) != 2 or any(h.proj.weight.shape != (4, 1024) for h in layer.hc)):
                continue
            if not hasattr(layer, "_plain_forward"):
                layer._plain_forward = layer.forward
            layer._gate_sigmoid = sys.modules[type(layer).__module__].gate_sigmoid
            layer._hc_strip = options.strip
            layer._fused_combine = (options.combine and options.dispatch == "grouped"
                                    and type(layer.experts).__name__ == "RoutedExperts"
                                    and "forward" not in vars(layer.experts)
                                    and layer.experts.up.shape == (12, 576, 512))
            layer.forward = types.MethodType(_bridge_forward, layer)
        if (options.interlayer and not getattr(model, "local_layers", ())
                and not hasattr(model, "post_fast") and all(hasattr(l, "_plain_forward") for l in model.layers)
                and model.streams == 2):
            if not hasattr(model, "_plain_features"):
                model._plain_features = model.features
            model.features = types.MethodType(_bridge_features, model)
    if options.witness and model.pointer.witness is not None:
        witness = model.pointer.witness
        witness.forward = types.MethodType(witness_forward, witness)
    if options.pass2 and not getattr(model, "vanilla", False):
        for reader in model.semantic.values():
            if not hasattr(reader, "_plain_scores"):
                reader._plain_scores = reader.scores
            reader._key_tile = options.key_tile
            reader.scores = types.MethodType(_stable_scores, reader)
    if options.bag:
        for reader in model.semantic.values():
            reader.forward = types.MethodType(bag_forward, reader)
    if options.rope:
        for layer in model.layers:
            if not hasattr(layer, "_original_rotate"):
                layer._original_rotate = layer.rotate
            layer.rotate = types.MethodType(rotate, layer)
    if options.qkv and model.c.d == 512 and (model.c.heads, model.c.kv, model.c.head) == (8, 4, 64):
        for layer in model.layers:
            if (hasattr(layer, "canon_k") or layer.qn.eps != 1.e-5 or layer.kn.eps != 1.e-5
                    or layer.qn.weight.dtype != torch.float32 or layer.kn.weight.dtype != torch.float32):
                continue
            if not hasattr(layer, "_plain_attention"):
                layer._plain_attention = layer.attention
            layer._split_dz = options.split_dz and hasattr(layer, "hc")
            layer._routed_trunk = bool(getattr(model, "sites", ()))
            layer._qkv_grad_rows = options.qkv_grad_rows if layer._routed_trunk else 0
            layer._attention_core = sys.modules[type(model).__module__.split("_")[0] + "_core"]
            layer.attention = types.MethodType(_qkv_attention, layer)
    if options.depth:
        for route in model.depth.values():
            route._strip_query = options.pass2
            route.forward = types.MethodType(native_route if options.native_depth else depth_forward, route)
    if getattr(model, "sites", ()):
        model.configure_dispatch("tiled")
    return model


def _launch(name, grid, *args, threads=256):
    from rocm_kernels import module
    module().launch(name, grid, *args, threads=threads)


class _Canon(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, rel):
        ctx.save_for_backward(x, weight, rel)
        out = torch.empty_like(x)
        rows, d = rel.numel(), x.shape[-1]
        _launch("canon", (d//256, rows, 1), out, x, weight, rel, d)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, weight, rel = ctx.saved_tensors
        rows, d = rel.numel(), x.shape[-1]
        dx = torch.empty_like(x)
        dw = torch.empty((math.ceil(rows/16), 4, d), device=x.device, dtype=torch.float32)
        _launch("canon_grad", (d//256, len(dw), 1), dx, dw, grad.contiguous(), x, weight, rel, rows, d)
        return dx, dw.sum(0), None


class _WindowCanon(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, rel, strip):
        ctx.save_for_backward(x, weight, rel)
        ctx.strip = strip
        out = torch.empty_like(x)
        rows, d = rel.numel(), x.size(-1)
        grid = (d // 512, (rows + strip - 1) // strip, 1)
        _launch("canon_window", grid, out, x, weight, rel, rows, d // 4, strip, threads=128)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, weight, rel = ctx.saved_tensors
        rows, d, strip = rel.numel(), x.size(-1), ctx.strip
        dx = torch.empty_like(x)
        dw = x.new_empty(((rows + strip - 1) // strip, 4, d))
        _launch("canon_window_grad", (d // 512, len(dw), 1), dx, dw, grad.contiguous(),
                x, weight, rel, rows, d // 4, strip, threads=128)
        return dx, dw.sum(0), None, None


def canon_forward(self, x, rel, cache=None, layer=0, branch=0):
    if (self.training and x.is_cuda and cache is None and x.dtype == self.weight.dtype == torch.float32
            and x.shape[:-1] == rel.shape and x.size(-1) % 256 == 0 and rel.dtype == torch.long
            and 0 < rel.numel() <= 65535 and self.weight.shape == (4, x.size(-1))):
        strip = getattr(self, "_window_rows", 16)
        if strip and x.size(-1) % 512 == 0:
            return _WindowCanon.apply(x.contiguous(), self.weight.contiguous(), rel.contiguous(), strip)
        return _Canon.apply(x.contiguous(), self.weight.contiguous(), rel.contiguous())
    return type(self).forward(self, x, rel, cache, layer, branch)


class _ReadHC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a):
        ctx.save_for_backward(x, a)
        out = x.new_empty((*x.shape[:-2], x.shape[-1]))
        _launch("hc_read", a.numel(), out, x, a)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, a = ctx.saved_tensors
        dx, da = torch.empty_like(x), torch.empty_like(a)
        _launch("hc_read_grad", a.numel(), dx, da, grad.contiguous(), x, a)
        return dx, da


class _WriteHC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, w0, w1, delta):
        ctx.save_for_backward(x, p, w0, w1, delta)
        out = torch.empty_like(x)
        _launch("hc_write", p.numel(), out, x, p, w0, w1, delta, int(delta.dtype == torch.bfloat16))
        return out

    @staticmethod
    def backward(ctx, grad):
        x, p, w0, w1, delta = ctx.saved_tensors
        grads = tuple(map(torch.empty_like, (x, p, w0, w1, delta)))
        _launch("hc_write_grad", p.numel(), *grads, grad.contiguous(), x, p, w0, w1, delta,
                int(delta.dtype == torch.bfloat16))
        return grads


class _Controls(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        n = x.numel() // 1024
        read = x.new_empty((*x.shape[:-2], 512))
        ctrl = x.new_empty((4, *x.shape[:-2], 1))
        inv = x.new_empty(n)
        normalized = weight.new_empty((n, 1024))
        _launch("hc_project", n, read, ctrl, inv, normalized, x, weight)
        ctx.save_for_backward(x, weight, inv, ctrl, normalized)
        return read, ctrl

    @staticmethod
    def backward(ctx, dr, dc):
        x, weight, inv, ctrl, normalized = ctx.saved_tensors
        dx = torch.empty_like(x)
        dl = weight.new_empty((len(inv), 4))
        _launch("hc_project_grad", len(inv), dx, dl, dr.contiguous(), dc.contiguous(),
                x, ctrl, inv, weight)
        return dx, dl.T @ normalized


def project_hc(self, streams):
    if (self.training and streams.is_cuda and streams.dtype == torch.float32
            and streams.shape[-2:] == (2, 512) and streams.is_contiguous()
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and self.proj.weight.shape == (4,1024)):
        h, ctl = _Controls.apply(streams, self.proj.weight.bfloat16().contiguous())
        p, _, w0, w1 = ctl.unbind(0)
        return h, (p, w0, w1)
    return hc_forward(self, streams)


def hc_forward(self, streams):
    if (not self.training or not streams.is_cuda or streams.dtype != torch.float32
            or streams.shape[-2:] != (2, 512) or not streams.is_contiguous()):
        return type(self).forward(self, streams)
    z = streams.flatten(-2)
    logits = self.proj(F.rms_norm(z, (1024,), eps=1e-5)).float()
    mix, read, write0, write1 = logits.split(1, -1)
    p = (mix + 3.).sigmoid()
    a = read.sigmoid()
    w0, w1 = 2. * (write0 + .2).sigmoid(), 2. * (write1 - .2).sigmoid()
    return _ReadHC.apply(streams, a.contiguous()), (p, w0, w1)


def hc_write(self, streams, controls, delta):
    if (self.training and streams.is_cuda and streams.dtype == torch.float32
            and streams.shape[-2:] == (2, 512) and streams.is_contiguous()
            and delta.dtype in (torch.float32, torch.bfloat16)
            and delta.numel() * 2 == streams.numel()
            and all(a.dtype == torch.float32 and a.numel() * 1024 == streams.numel() for a in controls)):
        return _WriteHC.apply(streams, *(a.contiguous() for a in controls), delta.contiguous())
    return type(self).write(streams, controls, delta)


# Fused AdamW on this wheel mutates HC weights without advancing _version.
# A cache must never span optimizer updates, even if a version is unchanged.
# A ContextVar keeps nested and independent forwards from seeing stale casts.
_update_casts = ContextVar("kora_update_casts", default=None)


def _shadow(module, weight):
    cache = _update_casts.get()
    if cache is None:
        return weight.detach().bfloat16().contiguous()
    key = (module, id(weight), weight._version, weight.device)
    if key not in cache:
        cache[key] = weight.detach().bfloat16().contiguous()
    return cache[key]


class _HCEntry(torch.autograd.Function):
    """Project P0, or write W0 and immediately project P1.

    The third result (the residual) is a normal differentiable edge. Its
    adjoint carries the write contribution to the previous projection.
    Autograd owns its lifetime and handles unconsumed outputs and replay.
    """

    @staticmethod
    def forward(ctx, x, weight, w16, prev, delta, strip, change, before):
        n = x.numel() // 1024
        stage = "hc_start2" if prev is None else "hc_middle2"
        mid = x if prev is None and change is None else torch.empty_like(x)
        h = x.new_empty((*x.shape[:-2], 512))
        ctrl, inv = x.new_empty((4, n)), x.new_empty(n)
        bf = int(delta is not None and delta.dtype == torch.bfloat16)
        _launch(stage, (n + strip - 1) // strip, h, ctrl, inv, mid, x, w16,
                prev if prev is not None else x, delta if delta is not None else x, bf, n, strip,
                change if change is not None else x, int(change is not None))
        ctx.corrected = change is not None
        ctx.save_for_backward(mid if ctx.corrected else x, weight, w16, ctrl, inv, prev, delta)
        ctx.stage, ctx.bf, ctx.strip = stage, bf, strip
        return h, ctrl, mid

    @staticmethod
    def backward(ctx, dr, dc, hand):
        x, weight, w16, ctrl, inv, prev, delta = ctx.saved_tensors
        n = len(inv)
        blocks = (n + ctx.strip - 1) // ctx.strip
        dx, dw = torch.empty_like(x), torch.empty_like(weight)
        part = x.new_empty((blocks, 4096))
        dp = torch.empty_like(prev) if prev is not None else None
        dd = torch.empty_like(delta) if delta is not None else None
        dh, db = (torch.empty_like(dr, memory_format=torch.contiguous_format) for _ in range(2)) if ctx.corrected else (dx, dx)
        _launch(ctx.stage + "_grad", blocks, dx, part, dp if dp is not None else dx,
                dd if dd is not None else dx, dr.contiguous(), dc.contiguous(), hand.contiguous(),
                x, w16, ctrl, inv, prev if prev is not None else x, delta if delta is not None else x,
                ctx.bf, n, ctx.strip, dh, db, int(ctx.corrected))
        _launch("hc_finish", 128, dw, part, blocks)
        return dx, dw, None, dp, dd, None, dh if ctx.corrected else None, db if ctx.corrected else None


def _stage(hc, x, prev=None, delta=None, strip=16, change=None, before=None):
    w = hc.proj.weight
    return _HCEntry.apply(x, w, _shadow(hc, w), prev, delta, strip, change, before)


def _last_write(hc, mid, ctrl, delta):
    shape = (*mid.shape[:-2], 1)
    return hc.write(mid, (ctrl[0].view(shape), ctrl[2].view(shape), ctrl[3].view(shape)), delta)


class _HCExit(torch.autograd.Function):
    """Last write, optional top-two combination and next-layer stream read."""

    @staticmethod
    def forward(ctx, mid, ctrl, shared, prob, values, slot, boundary):
        routed = prob is not None
        name = "hc_combine" if routed else "hc_exit"
        n = ctrl.size(1)
        out = torch.empty_like(mid)
        before = mid.new_empty(shared.shape) if boundary else mid.new_empty(0)
        sms, rms = [mid.new_empty(mid.shape[:-2] if routed else (0,)) for _ in range(2)]
        bf = int(shared.dtype == torch.bfloat16)
        inputs = (prob, values, slot) if routed else (mid, mid, mid)
        _launch(name, n, out, before if boundary else mid, sms if routed else mid,
                rms if routed else mid, mid, ctrl, shared, *inputs, bf, int(boundary))
        ctx.save_for_backward(mid, ctrl, shared, prob, values, slot)
        ctx.name_hip, ctx.bf, ctx.boundary = name, bf, int(boundary)
        ctx.mark_non_differentiable(sms, rms)
        return out, before, sms, rms

    @staticmethod
    def backward(ctx, grad, dbefore, _dsms, _drms):
        mid, ctrl, shared, prob, values, slot = ctx.saved_tensors
        dx, dc, ds = map(torch.empty_like, (mid, ctrl, shared))
        dp = dv = None
        args = (mid, mid, mid)
        if prob is not None:
            dp = torch.empty_like(prob)
            # Padded rows are inactive in the backward GEMMs as well.
            dv = torch.zeros_like(values)
            args = (prob, values, slot)
        _launch(ctx.name_hip + "_grad", ctrl.size(1), dx, dc, ds, dp if dp is not None else dc,
                dv if dv is not None else ds, grad.contiguous(), dbefore.contiguous() if ctx.boundary else mid, mid, ctrl,
                shared, *args, ctx.bf, ctx.boundary)
        return dx, dc, ds, dp, dv, None, None


def _exit_stage(layer, z, shared, mid, ctrl, boundary=False):
    e = layer.experts
    if e is not None and layer._fused_combine:
        # Keep the frozen FP32 router and tie order. Only ordinary top-two
        # sites can use this formula. Gated, signed and returning sites keep
        # their own combination and still use the grouped dispatch.
        moe = sys.modules[type(e).__module__]
        ids, prob, margin = moe.selection(z.reshape(-1, 512), e.router.weight, e.bias)
        (values, slot), counts, overflow, work = grouped(
            z.reshape(-1, 512), ids, e.up, e.down, sorted_output=True)
        out, before, sms, rms = _HCExit.apply(mid, ctrl, shared.contiguous(), prob.contiguous(),
                                             values, slot, boundary)
        shape = z.shape[:-1]
        info = dict(ids=ids.view(*shape, 2), probs=prob.detach().view(*shape, 2),
                    margin=margin.view(*shape), counts=counts, overflow=overflow,
                    work=work, shared_ms=sms, routed_ms=rms)
    else:
        delta, info = (e(z, shared, trial=False) if e is not None else (shared, None))
        out, before, _, _ = _HCExit.apply(mid, ctrl, delta.contiguous(), None, None, None, boundary)
    return out, before, info


def _bridge_forward(self, x, rope, allowed, cache, i, value0, route, rel, *, trial=False):
    if (not self.training or cache is not None or not x.is_cuda or trial
            or x.dtype != torch.float32 or not x.is_contiguous() or x.shape[-2:] != (2, 512)
            or not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16):
        return self._plain_forward(x, rope, allowed, cache, i, value0, route, rel, trial=trial)
    return _bridge_body(self, x, rope, allowed, i, value0, route, rel)[:3]


def _bridge_body(self, x, rope, allowed, i, value0, route, rel, change=None, before=None):
    h, c1, carry = _stage(self.hc[0], x, strip=self._hc_strip, change=change, before=before)
    z = self.canon[0](self.pre(h), rel, None, i, 0)
    a, value0 = self.attention(z, rope, allowed, None, i, value0, route)
    a = a * self._gate_sigmoid(self, self.output_gate(z)).unsqueeze(-1)
    d = self.out(a.flatten(2)).contiguous()
    h, c2, mid = _stage(self.hc[1], carry, c1, d, self._hc_strip)
    z = self.canon[1](self.post(h), rel, None, i, 1)
    out, next_h, info = _exit_stage(self, z, self.mlp(z), mid, c2, boundary=change is not None)
    return out, value0, info, next_h


def _bridge_features(self, ids, cache=None, isolated=None, stable_decode=False, addresses_only=False,
                     prepared=None, *, trial=False, draws=None):
    """Fast two-stream training only. Keep the v10/v11 feature and diagnostic contracts."""
    if (not self.training or cache is not None or not ids.is_cuda or trial or addresses_only
            or stable_decode or ids.ndim != 2 or not 0 < ids.size(1) <= self.c.context
            or not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16):
        return self._plain_features(ids, cache=cache, isolated=isolated, stable_decode=stable_decode,
                                    addresses_only=addresses_only, prepared=prepared, trial=trial, draws=draws)
    owner = sys.modules[type(self).__module__]
    a, b = owner.history_ids(ids, None)
    rel, allowed = prepared if prepared is not None else owner.masks(ids, None, isolated)
    rope = tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())
    x = self.emb(ids)
    mem = self.memory(a, b, ids, None if draws is None else draws[0])
    info = dict(semantic={}, depth={}, moe={}, address_replays=0)
    value0 = bank = None
    x = owner.seed_streams(x, self.streams).contiguous()
    before = owner.read_streams(x)
    for i, block in enumerate(self.layers):
        h = before
        if i % self.c.depth_stride == 0:
            anchor = F.rms_norm(h.float(), (self.c.d,), eps=1.e-5).unsqueeze(-2)
            bank = anchor if bank is None else torch.cat((bank, anchor), -2)
        route = None
        if i:
            route = self.depth[str(i)]
            h, info["depth"][str(i)] = route(h, bank)
        if i in self.c.static_layers:
            h = self.memory.inject(h, mem, self.c.static_layers.index(i))
        if str(i) in self.semantic:
            detail = {}
            if owner.__name__ == "v10_models":
                h = self.semantic[str(i)](h, detail, self.bank, None, str(i))
            else:
                dynamic = self.fast if i == self.c.readers[-1] else None
                h = self.semantic[str(i)](h, detail, self.bank, None, str(i), dynamic, ids, None)
            info["semantic"][str(i)] = detail
        x, value0, details, before = _bridge_body(
            block, x, rope, allowed, i, value0, route, rel, h.contiguous(), before)
        if details is not None:
            info["moe"][str(i)] = details
    h = self.final(before)
    info["pointer"] = self.pointer(h, ids, a, b, allowed, None, None if draws is None else draws[1])
    return h, info


class _ExpertRows(torch.autograd.Function):
    """Gather BF16 for the BMM but sum all expert adjoints in FP32."""

    @staticmethod
    def forward(ctx, expert, owner, ends):
        ctx.save_for_backward(owner, ends)
        ctx.size = expert.shape
        return expert.bfloat16().index_select(0, owner)

    @staticmethod
    def backward(ctx, grad):
        owner, ends = ctx.saved_tensors
        if ends is not None:
            acc = grad.new_empty(ctx.size, dtype=torch.float32)
            size = acc[0].numel()
            _launch("reduce_expert", (math.ceil(size / 256), len(acc), 1), acc, grad.contiguous(), ends, size)
            return acc, None, None
        acc = grad.new_zeros(ctx.size, dtype=torch.float32)
        return acc.index_add_(0, owner, grad.float()), None, None


class _Pack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slot, extent, origin):
        ctx.native = origin is not None
        ctx.save_for_backward(slot)
        ctx.dtype = x.dtype
        d = x.size(1)
        if ctx.native:
            packed = torch.empty(extent, d, device=x.device, dtype=torch.bfloat16)
            _launch("pack_input", extent, packed, x.contiguous(), origin)
            return packed
        packed = torch.zeros(extent, d, device=x.device, dtype=torch.bfloat16)
        packed.index_copy_(0, slot, x.bfloat16().repeat_interleave(2, 0))
        return packed

    @staticmethod
    def backward(ctx, grad):
        (slot,) = ctx.saved_tensors
        if ctx.native:
            dx = torch.empty(len(slot) // 2, 512, device=grad.device, dtype=torch.float32)
            _launch("pack_grad", len(dx), dx, grad.contiguous(), slot)
            return dx, None, None, None
        both = grad.index_select(0, slot).to(ctx.dtype).view(-1, 2, grad.size(-1))
        return both[:, 0] + both[:, 1], None, None, None


def compact(x, ids, up, down, height, native=False):
    """Stable dropless route packing with no host-visible counts or capacity."""
    experts, dim = len(up), x.size(-1)
    flat = ids.flatten()
    n = flat.numel()
    if not height:
        height = math.ceil(n / (4 * experts * 16)) * 16
    # Each nonempty expert wastes at most height-1 slots. The total is
    # a multiple of height. This bound holds even if all routes collapse.
    tiles = (n + (height - 1) * min(experts, n)) // height
    counts = flat.new_zeros(experts).scatter_add_(0, flat, torch.ones_like(flat))
    order = flat.argsort(stable=True)
    blocks = (counts + height - 1) // height
    ends = blocks.cumsum(0)
    pad = (ends - blocks) * height - (counts.cumsum(0) - counts)
    positions = torch.arange(n, device=x.device) + pad[flat.index_select(0, order)]
    slot = torch.empty_like(order).scatter_(0, order, positions)
    tile = torch.arange(tiles, device=x.device)
    owner = (tile[:, None] >= ends[None, :]).sum(-1)
    owner = torch.where(tile < ends[-1], owner, 0)
    origin = None
    if native and dim == 512 and x.dtype == torch.float32 and slot.dtype == torch.long:
        origin = flat.new_full((tiles * height,), -1).scatter_(0, positions, order // 2)
    if not native:
        ends = None
    with torch.autocast("cuda", enabled=False):
        rows = _Pack.apply(x, slot, tiles * height, origin).view(tiles, height, dim)
        a = torch.bmm(rows, _ExpertRows.apply(up, owner, ends).mT)
        b = torch.bmm(F.relu(a).square(), _ExpertRows.apply(down, owner, ends).mT)
        y = b.flatten(0, 1).index_select(0, slot).view(-1, 2, dim)
    return y, counts, counts.new_zeros((), dtype=torch.bool), counts.new_full((), tiles * height)


def _moe_plan(ids, experts):
    """Stable 64-row table, including an explicit empty record for unused tiles."""
    ids = ids.contiguous()
    n = ids.numel()
    if ids.dtype != torch.long or not 1 <= experts <= 24 or not n or ids.shape[-1] != 2:
        raise ValueError("the grouped plan expects nonempty, top-2 int64 IDs and 1..24 experts")
    blocks, nt = (n + 255) // 256, (n + 63 * min(n, experts)) // 64
    rank = ids.new_empty(n, dtype=torch.int32)
    prefix = rank.new_empty((blocks, experts))
    tiles, ranges = rank.new_empty((nt, 4)), rank.new_empty((experts, 2))
    slot, order = torch.empty_like(rank), rank.new_empty(nt * 64)
    counts, work = ids.new_empty(experts), ids.new_empty(())
    _launch("moe_count", blocks, rank, prefix, ids, n, experts)
    _launch("moe_scan", 1, prefix, tiles, ranges, counts, work, blocks, experts, nt)
    _launch("moe_place", blocks, slot, order, ids, rank, prefix, ranges, n, experts)
    return slot, order, tiles, ranges, counts, work


def _moe_mm(name, a, b, tiles, pre=None):
    cols = 576 if name in ("moe_up", "moe_ddown") else 512
    y = a.new_empty((len(a), cols))
    _launch(name, (len(tiles), cols // 64, 1), y, a, b, tiles,
            a if pre is None else pre, threads=128)
    return y


def _moe_dw(name, g, x, ranges):
    out = g.new_empty((len(ranges), g.size(1), x.size(1)), dtype=torch.float32)
    _launch(name, (x.size(1) // 64, g.size(1) // 64, len(ranges)), out, g, x, ranges, threads=128)
    return out


class _Grouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, up, down, slot, order, tiles, ranges):
        w0, w1 = _shadow("up", up), _shadow("down", down)
        packed = w0.new_empty((len(order), 512))
        _launch("moe_pack8", len(order) // 4, packed, x, order, tiles)
        a = _moe_mm("moe_up", packed, w0, tiles)
        y = _moe_mm("moe_down", a, w1, tiles)
        ctx.save_for_backward(packed, w0, w1, a, tiles, ranges, slot)
        return y

    @staticmethod
    def backward(ctx, grad):
        packed, w0, w1, a, tiles, ranges, slot = ctx.saved_tensors
        g = grad.contiguous()
        da = _moe_mm("moe_ddown", g, w1, tiles, a)
        dw1 = _moe_dw("moe_wdown", g, a, ranges)
        dz = _moe_mm("moe_dup", da, w0, tiles)
        dw0 = _moe_dw("moe_wup", da, packed, ranges)
        n = len(slot) // 2
        dx = packed.new_empty((n, 512), dtype=torch.float32)
        _launch("moe_merge", (n + 3) // 4, dx, dz, slot, n)
        return dx, dw0, dw1, None, None, None, None


class _Unsort(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, slot):
        ctx.save_for_backward(slot)
        ctx.size = y.shape
        out = y.new_empty((len(slot) // 2, 2, 512))
        _launch("moe_unsort", (len(slot) + 3) // 4, out, y, slot, len(slot), 0)
        return out

    @staticmethod
    def backward(ctx, grad):
        (slot,) = ctx.saved_tensors
        g = grad.new_zeros(ctx.size)
        _launch("moe_unsort", (len(slot) + 3) // 4, g, grad.contiguous(), slot, len(slot), 1)
        return g, None


def grouped(x, ids, up, down, *, sorted_output=False):
    if (x.ndim != 2 or x.size(1) != 512 or x.dtype != torch.float32 or not x.is_cuda
            or ids.shape != (len(x), 2) or up.shape != (len(up), 576, 512)
            or down.shape != (len(up), 512, 576) or not up.is_contiguous() or not down.is_contiguous()
            or any(t.device != x.device for t in (ids, up, down))):
        raise ValueError("unsupported grouped operands")
    slot, order, tiles, ranges, counts, work = _moe_plan(ids, len(up))
    out = _Grouped.apply(x.contiguous(), up, down, slot, order, tiles, ranges)
    values = (out, slot) if sorted_output else _Unsort.apply(out, slot)
    return values, counts, counts.new_zeros((), dtype=torch.bool), work


class _Witness(torch.autograd.Function):
    @staticmethod
    def forward(ctx, score, legal, confirmed, credit, trust):
        raw = score.masked_fill(~legal, torch.finfo(score.dtype).min).softmax(-1) * legal
        hit = (legal & confirmed).contiguous()
        count = legal.sum(-1, dtype=torch.int32)
        out = torch.empty_like(score)
        extra, lift, inv = (torch.empty_like(count, dtype=torch.float32) for _ in range(3))
        _launch("witness", count.numel(), out, extra, lift, inv, raw, score, hit,
                count, credit, trust, score.size(-1))
        ctx.save_for_backward(raw, hit, count, credit, trust, lift, inv)
        ctx.mark_non_differentiable(lift)
        return out, extra, lift

    @staticmethod
    def backward(ctx, grad, de, _dlift):
        raw, hit, count, credit, trust, lift, inv = ctx.saved_tensors
        ds, dc = torch.empty_like(raw), torch.empty_like(lift)
        _launch("witness_grad", count.numel(), ds, dc, grad.contiguous(), de.contiguous(), raw,
                hit, count, credit, trust, inv, raw.size(-1))
        return ds, None, None, dc.sum(), (de*lift).sum()


def witness_forward(self, score, legal, confirmed, cache):
    if (self.training and score.is_cuda and cache is None and score.dtype == torch.float32
            and score.ndim == 3 and score.size(1) == score.size(2) <= 1024
            and self.credit.dtype == self.trust.dtype == torch.float32
            and confirmed.dtype == legal.dtype == torch.bool):
        return _Witness.apply(score.contiguous(), legal, confirmed, self.credit, self.trust)
    return type(self).forward(self, score, legal, confirmed, cache)


class _KeyProduct(torch.autograd.Function):
    """Fixed-order FP32 reduction for long skinny semantic key gradients."""

    @staticmethod
    def forward(ctx, query, keys, tile):
        ctx.tile = tile
        ctx.save_for_backward(query, keys)
        return torch.bmm(query, keys.mT)

    @staticmethod
    def backward(ctx, grad):
        query, keys = ctx.saved_tensors
        dq = torch.bmm(grad, keys)
        dk = None
        for start in range(0, query.size(1), ctx.tile):
            q = query[:, start:start+ctx.tile]
            g = grad[:, start:start+ctx.tile]
            part = torch.bmm(q.mT, g)
            dk = part if dk is None else dk + part
        return dq, dk.mT, None


def _stable_scores(self, z, bank):
    # At B12 the long reduction affected exactly bank.k1, bank.k2 and
    # bank.u in repeated step-one gradient hashes. Do not change selection.
    if not self.training or not z.is_cuda or z.numel() // z.size(-1) <= self._key_tile:
        return self._plain_scores(z, bank)
    q = self.query(z).reshape(-1, self.c.sem_heads, 2, self.c.sem_key).transpose(0, 1)
    a, b = F.normalize(q, dim=-1, eps=1.e-8).unbind(2)
    tau = self.log_tau.clamp(math.log(2.), math.log(32.)).exp()[:, None, None]
    left = _KeyProduct.apply(a, F.normalize(bank.k1, dim=-1), self._key_tile) * tau
    right = _KeyProduct.apply(b, F.normalize(bank.k2, dim=-1), self._key_tile) * tau
    pair = F.normalize(torch.cat((a[..., :8], b[..., :8]), -1), dim=-1)
    d = _KeyProduct.apply(pair, F.normalize(bank.u, dim=-1), self._key_tile)
    result = (left, right, d - d.mean(-1, keepdim=True))
    return result if type(self).__module__ == "v10_semantic" else (*result, a)


def bag_forward(self, h, info, bank, replay=None, layer=None, dynamic=None, ids=None, cache=None):
    if not self.training or not h.is_cuda or cache is not None or dynamic is not None:
        return type(self).forward(self, h, info, bank, replay, layer, dynamic, ids, cache)
    z, idx, prob, _ = self.route(h, bank, replay, layer)
    rows = (idx + self.offset).reshape(-1, self.top)
    values = F.embedding_bag(rows, bank.values.weight, mode="sum",
                             per_sample_weights=prob.reshape(-1, self.top))
    read = self.read(values.view(*h.shape[:2], -1))
    gate = self.gate(torch.cat((z, read), -1)).float().sigmoid()
    idx, permutation = idx.sort(dim=-1)
    info.update(slots=idx, probs=prob.detach().gather(-1, permutation), gate=gate.detach().squeeze(-1))
    return h + gate * self.out(read)


class _Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, co, si, rotated):
        ctx.save_for_backward(co, si)
        ctx.rotated = rotated
        out = torch.empty_like(x)
        n = x.numel() // 2
        _launch("rope_pairs", math.ceil(n / 256), out, x, co, si, x.size(-2), n, rotated, 0)
        return out

    @staticmethod
    def backward(ctx, grad):
        co, si = ctx.saved_tensors
        g = grad.contiguous()
        dx = torch.empty_like(g)
        n = g.numel() // 2
        _launch("rope_pairs", math.ceil(n / 256), dx, g, co, si, g.size(-2), n, ctx.rotated, 1)
        return dx, None, None, None


def rotate(self, x, rope):
    if (self.training and x.is_cuda and x.size(-1) == 64 and x.dtype == torch.bfloat16
            and all(a.dtype == torch.float32 and not a.requires_grad and a.is_contiguous()
                    and a.numel() == x.size(0)*x.size(1)*32 for a in rope)):
        return _Rotate.apply(x.contiguous(), *rope, 16 if getattr(self, "partial", False) else 32)
    return self._original_rotate(x, rope)


class _QKVLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, wq, wkv, joined, split, tile):
        ctx.split, ctx.tile = split, tile
        x = z.reshape(-1, 512).bfloat16()
        ctx.dtype, ctx.shape = z.dtype, z.shape
        ctx.save_for_backward(x, joined)
        return x @ joined.T

    @staticmethod
    def backward(ctx, grad):
        x, joined = ctx.saved_tensors
        if ctx.split:
            # Eager converts the two independently rounded activation
            # gradients to FP32 before their sum.
            gq, gkv = grad.chunk(2, dim=1)
            wq, wkv = joined.chunk(2)
            dz = (gq @ wq).float().add_(gkv @ wkv)
        else:
            dz = grad @ joined
        # Parallel BF16 tiles, then one deterministic FP32 reduction.
        # Avoid a single long reduction over the complete routed batch.
        if ctx.tile and len(x) > ctx.tile and len(x) % ctx.tile == 0:
            parts = len(x) // ctx.tile
            dw = torch.bmm(grad.view(parts, -1, 1024).mT, x.view(parts, -1, 512)).sum(0, dtype=torch.float32)
        else:
            dw = (grad.T @ x).float()
        dq, dkv = dw.chunk(2)
        return dz.to(ctx.dtype).view(ctx.shape), dq, dkv, None, None, None


class _QKVPost(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, wq, wk, co, si, value0, logits, rotated):
        n = len(raw)
        q = raw.new_empty((n, 8, 64))
        k, v = (raw.new_empty((n, 4, 64)) for _ in range(2))
        stats = wq.new_empty((n, 12))
        mix = int(logits is not None)
        v0, log = (value0, logits) if mix else (raw, wq)
        _launch("qkv_post", ((n + 7) // 8, 3, 1), q, k, v, stats, raw, wq, wk, co, si,
                v0, log, mix, rotated, n)
        ctx.save_for_backward(raw, stats, wq, wk, co, si, value0, logits)
        ctx.rotated = rotated
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        raw, stats, wq, wk, co, si, value0, logits = ctx.saved_tensors
        n = len(raw)
        draw = torch.empty_like(raw)
        part = wq.new_empty((3, n, 64))
        da, db = torch.empty_like(wq), torch.empty_like(wk)
        mix = int(logits is not None)
        if mix:
            v0, log = value0, logits
            dv0, dl = torch.empty_like(value0), torch.empty_like(logits)
            dp = wq.new_empty((n, 4))
        else:
            v0, log, dv0, dl, dp = raw, wq, draw, da, part
        _launch("qkv_backward", ((n + 7) // 8, 3, 1), draw, part, dv0, dp,
                dq.contiguous(), dk.contiguous(), dv.contiguous(), raw, stats, wq, wk, co, si,
                v0, log, mix, ctx.rotated, n)
        _launch("qkv_finish", 128 + 4*mix, da, db, dl, part, dp, log, mix, n)
        return draw, da, db, None, None, dv0 if mix else None, dl if mix else None, None


def _project_qkv(layer, z, rope, value0, route):
    wq, wkv = layer.q.weight, layer.kv.weight
    cache = _update_casts.get()
    key = (layer, id(wq), wq._version, id(wkv), wkv._version, z.device)
    joined = cache.get(key) if cache is not None else None
    if joined is None:
        with torch.no_grad():
            joined = torch.cat((wq, wkv)).bfloat16()
        if cache is not None:
            cache[key] = joined
    # Retain independent Q / KV rounding on routed trunks and on the
    # longest dense reductions. Short dense GEMMs use a single adjoint.
    split = layer._split_dz and (layer._routed_trunk or z.size(0) >= 12)
    raw = _QKVLinear.apply(z, wq, wkv, joined, split, layer._qkv_grad_rows)
    v0 = value0.transpose(1, 2).reshape(-1, 4, 64).contiguous() if route is not None else None
    logits = route.value_logits if route is not None else None
    q, k, v = _QKVPost.apply(raw, layer.qn.weight, layer.kn.weight, *rope, v0, logits,
                             16 if getattr(layer, "partial", False) else 32)
    return tuple(a.view(*z.shape[:2], -1, 64).transpose(1, 2) for a in (q, k, v))


def _qkv_attention(self, z, rope, allowed, cache, i, value0, route):
    if (not self.training or cache is not None or not z.is_cuda or z.dtype not in (torch.float32, torch.bfloat16)
            or not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16
            or getattr(self, "sink", None) is not None or hasattr(route, "mix_values")
            or (route is not None and (value0 is None or route.value_logits.shape != (4,)))
            or not all(a.is_contiguous() and a.dtype == torch.float32 and not a.requires_grad
                       and a.numel() == z.shape[0]*z.shape[1]*32 for a in rope)):
        return self._plain_attention(z, rope, allowed, cache, i, value0, route)
    if z.size(0) == 12 and i == 0:
        torch.cuda.synchronize()
    q, k, v = _project_qkv(self, z, rope, value0, route)
    core = self._attention_core
    mask = None if allowed is None else allowed[:, None]
    if core.__name__ == "v9_core":
        a = core.tile_attention(q, k, v, is_causal=allowed is None, attn_mask=mask)
    else:
        if i == 0:
            value0 = v
        a = core.tile_attention(q, k, v, is_causal=allowed is None, attn_mask=mask, training=True)
    return a.transpose(1, 2), value0


class _Route(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bank, query, identity, strip):
        ctx.strip = strip
        b, t, k, _ = bank.shape
        y = torch.empty_like(x)
        weights, scale = x.new_empty((b, t, k+1)), x.new_empty((b, t))
        _launch(f"route{k}", b*t, y, weights, scale, x, bank, query, identity)
        ctx.save_for_backward(x, bank, query, weights, scale)
        ctx.mark_non_differentiable(weights)
        return y, weights

    @staticmethod
    def backward(ctx, grad, _dweights):
        x, bank, query, weights, scale = ctx.saved_tensors
        b, t, k, _ = bank.shape
        dx, db = torch.empty_like(x), torch.empty_like(bank)
        if ctx.strip:
            blocks = (b*t + 7) // 8
            dq, di = x.new_empty((blocks, 512)), x.new_empty(blocks)
            _launch(f"route_strip{k}", blocks, dx, db, dq, di, grad.contiguous(),
                    x, bank, query, weights, scale, b*t)
            return dx, db, dq.sum(0), di.sum(), None
        dq, di = torch.empty_like(x), torch.empty_like(scale)
        _launch(f"route_grad{k}", b*t, dx, db, dq, di, grad.contiguous(), x, bank, query, weights, scale)
        return dx, db, dq.sum((0, 1)), di.sum(), None


def native_route(self, x, bank):
    if (self.training and x.is_cuda and x.shape[-1] == 512 and 1 <= bank.shape[-2] <= 4
            and all(a.dtype == torch.float32 and a.is_contiguous()
                    for a in (x, bank, self.query, self.identity_logit))):
        return _Route.apply(x, bank, self.query, self.identity_logit, getattr(self, "_strip_query", True))
    return depth_forward(self, x, bank)


class _Scores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bank, query):
        ctx.save_for_backward(bank, query)
        return F.linear(bank, query[None]).squeeze(-1)

    @staticmethod
    def backward(ctx, grad):
        bank, query = ctx.saved_tensors
        g = grad[..., None]
        return g * query, (bank * g).sum((0, 1, 2))


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, bank):
        ctx.save_for_backward(weights, bank)
        b, t, k, d = bank.shape
        return torch.bmm(weights.reshape(b*t, 1, k), bank.reshape(b*t, k, d)).view(b, t, d)

    @staticmethod
    def backward(ctx, grad):
        weights, bank = ctx.saved_tensors
        g = grad.unsqueeze(-2)
        return (g * bank).sum(-1), g * weights[..., None]


def depth_forward(self, x, bank):
    # This K is a count of depth anchors, usually one to four. On gfx1100
    # the backward of a [BT,1,K] by [BT,K,D] BMM spends most of its time in
    # the [BT,1,D] by [BT,D,K] gradient. Use two pointwise reductions.
    if not self.training or not x.is_cuda:
        return type(self).forward(self, x, bank)
    with torch.autocast("cuda", enabled=False):
        b, t, k, _ = bank.shape
        score = _Scores.apply(bank, self.query)
        null = (self.identity_logit + math.log(k)).expand(b, t, 1)
        weights = torch.cat((null, score), -1).softmax(-1)
        read = _Read.apply(weights[..., 1:], bank)
        scale = (x.float().square().mean(-1, keepdim=True) + 1e-5).sqrt()
        return x * weights[..., :1] + scale * read, weights.detach()


class _Vocab(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, z):
        rows = logits.size(0)
        nll, peak, penalty, norm = [torch.empty(rows, dtype=torch.float32, device=logits.device)
                                    for _ in range(4)]
        ctx.z = float(z)
        _launch("vocab_loss", rows, nll, peak, penalty, norm, logits, labels, ctx.z)
        ctx.save_for_backward(logits, labels, norm)
        ctx.mark_non_differentiable(peak)
        return nll, peak, penalty

    @staticmethod
    def backward(ctx, dn, _dpeak, dz):
        logits, labels, norm = ctx.saved_tensors
        grad = torch.empty_like(logits)
        _launch("vocab_grad", (len(labels), 8, 1), grad, logits, labels, norm,
                dn.contiguous(), dz.contiguous(), ctx.z)
        return grad, None, None


def _legacy_ce(hidden, weight, labels, chunk, confidence, z_loss):
    h = hidden.flatten(0, -2)
    y = labels.flatten().contiguous()
    values = []
    for i in range(0, len(y), chunk):
        logits = F.linear(h[i:i+chunk], weight)
        values.append(_Vocab.apply(logits.contiguous(), y[i:i+chunk], z_loss or 0.))
    nll, peak, z = zip(*values)
    result = (torch.cat(nll).view_as(labels), torch.cat(peak).view_as(labels) if confidence else None)
    return (*result, torch.cat(z).view_as(labels)) if z_loss is not None else result


class _TiedHead(torch.autograd.Function):
    """One weight cast. Accumulate all tiles in FP32, even with BF16 autocast."""

    @staticmethod
    def forward(ctx, h, weight, labels, z, chunk):
        with torch.autocast("cuda", enabled=False):
            x = h.bfloat16().contiguous()
            w = weight.bfloat16().contiguous()
            logits = x @ w.T
        nll, peak, penalty, norm = [h.new_empty(len(h), dtype=torch.float32) for _ in range(4)]
        _launch("vocab_loss8", len(h), nll, peak, penalty, norm, logits, labels, z)
        ctx.save_for_backward(x, w, logits, labels, norm)
        ctx.z, ctx.chunk, ctx.dtype = z, chunk, h.dtype
        if len(h) >= 12288:
            torch.cuda.synchronize()
        ctx.mark_non_differentiable(peak)
        return nll, peak, penalty

    @staticmethod
    def backward(ctx, dn, _dpeak, dz):
        x, w, logits, labels, norm = ctx.saved_tensors
        g = torch.empty_like(logits)
        _launch("vocab_grad8", (len(labels), 8, 1), g, logits, labels, norm,
                dn.contiguous(), dz.contiguous(), ctx.z)
        with torch.autocast("cuda", enabled=False):
            dx = g @ w
            # The wheel routes mm(..., out_dtype=float32) through a slow
            # fallback on gfx1100. Preserve eager's BF16 per-tile GEMM and
            # accumulate the rounded tiles in reverse order in one FP32 buffer.
            dw = None
            for i in reversed(range(0, len(x), ctx.chunk)):
                tile = g[i:i+ctx.chunk].T @ x[i:i+ctx.chunk]
                if dw is None:
                    dw = tile.float()
                else:
                    dw.add_(tile)
        if len(x) >= 12288:
            torch.cuda.synchronize()
        return dx.to(ctx.dtype), dw, None, None, None


def hip_ce(hidden, weight, labels, chunk, confidence, z_loss):
    h = hidden.flatten(0, -2)
    y = labels.flatten().contiguous()
    nll, peak, z = _TiedHead.apply(h, weight, y, float(z_loss or 0.), chunk)
    result = (nll.view_as(labels), peak.view_as(labels) if confidence else None)
    return (*result, z.view_as(labels)) if z_loss is not None else result


def direct_ce(core, hidden, weight, labels, chunk, confidence, z_loss):
    h = hidden.flatten(0, -2)
    y = labels.flatten()
    values = [core._head_tile(h[i:i+chunk], weight, y[i:i+chunk], confidence, z_loss or 0.)
              for i in range(0, len(y), chunk)]
    nll, peak, z = zip(*values)
    result = (torch.cat(nll).view_as(labels), torch.cat(peak).view_as(labels) if confidence else None)
    return (*result, torch.cat(z).view_as(labels)) if z_loss is not None else result


def _binary(x, y, a, b=None):
    if not (x.is_contiguous() and y.is_contiguous()):
        z = x.float() * a
        return (z + (y.float() if b is None else y.float() * b)).bfloat16()
    out = torch.empty_like(x)
    n = x[0].numel()
    _launch("polar_axpby", (math.ceil(n/1024), len(x), 1), out, x, y, a,
            a if b is None else b, n, int(b is None))
    return out


def _scale(x, factors, initial):
    out = torch.empty_like(x, dtype=torch.bfloat16)
    n = x[0].numel()
    _launch("polar_scale", (math.ceil(n/1024), len(x), 1), out, x, factors, n, int(initial))
    return out


def _polar5(optim, original, g, dtype=None, *, classic=False):
    """Match the five batched short-side quintics and the late energy refinements."""
    if (classic or not g.is_cuda or g.dtype != torch.float32 or not g.is_contiguous()
            or g.ndim != 3 or g.numel() < 2**21 or dtype not in (None, torch.bfloat16)):
        return original(g, dtype, classic=classic)
    rows, cols = g.shape[-2:]
    with torch.autocast("cuda", enabled=False):
        x = _scale(g, g.norm(dim=(-2, -1), keepdim=True).clamp_min(1.e-7), True)
        if rows > cols:
            x = x.mT
        a, b, c = optim.FAST_QUINTIC
        for i in range(5):
            gram = torch.bmm(x, x.mT)
            if i == 0:
                square = torch.bmm(gram, gram)
                scale = .97 * square.float().norm(dim=(-2,-1), keepdim=True).clamp_min(1.e-12).pow(-.25)
                s2 = scale.square()
                x = _scale(x, scale, False)
                correction = _binary(gram, square, b*s2, c*s2.square())
            elif i < 3:
                correction = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            else:
                energy = gram.diagonal(dim1=-2, dim2=-1).float().mean(-1)[:,None,None]
                ratio = ((.8 - energy) / .3).clamp(0., 1.)
                a0, a1, a2 = (ref + (value-ref)*ratio for value,ref in
                              zip(optim.FAST_QUINTIC, optim.REFINE_QUINTIC, strict=True))
                correction = _binary(gram, torch.bmm(gram, gram), a1, a2)
                x = _binary(x, torch.bmm(correction, x), a0)
                continue
            x = torch.baddbmm(x, correction, x, beta=a)
        return x.mT if rows > cols else x


@contextlib.contextmanager
def execution(model, options):
    """Only override the frozen call sites during one local, single-owner run."""
    from unittest.mock import patch
    pkg = type(model).__module__.split("_")[0]
    core = sys.modules[pkg + "_core"]
    moe = sys.modules[pkg + "_moe"]
    old_dispatch, old_ce = moe.dispatch, core.chunked_ce

    def dispatch(x, ids, up, down, path, *, capacity=None, trial=False, **kwargs):
        if (path == "tiled" and x.is_cuda and ids.size(-1) == 2 and model.training and not trial
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16):
            if options.dispatch == "grouped":
                if (x.size(-1) == 512 and x.dtype == torch.float32 and len(x) and len(up) <= 24
                        and up.shape[-2:] == (576, 512) and ids.dtype == torch.long):
                    return grouped(x, ids, up, down)
                return compact(x, ids, up, down, options.tile, True)
            if options.dispatch in ("compact", "native"):
                return compact(x, ids, up, down, options.tile, options.dispatch == "native")
            if options.dispatch == "padded":
                n = (len(x) * 2 + len(up) - 1) // len(up)
                capacity = min(len(x), ((n * 5 + 511) // 512) * 128)
                path = "padded"
            if options.dispatch == "exact":
                path = "exact"
        return old_dispatch(x, ids, up, down, path, capacity=capacity, trial=trial, **kwargs)

    def ce(hidden, weight, labels, chunk=512, confidence=True, *, z_loss=None):
        if model.training and hidden.is_cuda and torch.is_grad_enabled():
            if (options.ce == "hip" and weight.shape[0] == 16384 and labels.dtype == torch.long
                    and labels.shape == hidden.shape[:-1] and torch.is_autocast_enabled("cuda")
                    and torch.get_autocast_dtype("cuda") == torch.bfloat16):
                head = hip_ce if options.pass2 else _legacy_ce
                tile = (options.routed_chunk if options.routed_chunk and getattr(model, "sites", ())
                        else options.chunk)
                return head(hidden, weight, labels, tile, confidence, z_loss)
            if options.ce == "direct":
                return direct_ce(core, hidden, weight, labels, options.chunk, confidence, z_loss)
            chunk = options.chunk
        return old_ce(hidden, weight, labels, chunk, confidence, z_loss=z_loss)

    with contextlib.ExitStack() as stack:
        if options.polar:
            from functools import partial
            optim = sys.modules[pkg + "_optim"]
            stack.enter_context(patch.object(optim, "polar5", partial(_polar5, optim, optim.polar5)))
        if options.dispatch != "tiled":
            stack.enter_context(patch.object(moe, "dispatch", dispatch))
        if options.ce != "checkpoint" or options.chunk != 1024:
            stack.enter_context(patch.object(core, "chunked_ce", ce))
        yield


class _Flash(torch.autograd.Function):
    """Causal AOTriton over contiguous document spans, with native 8:4 GQA."""

    @staticmethod
    def forward(ctx, q, k, v, cu, width):
        out, norm, rng, unused, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu, cu, width, width, 0., True, False)
        ctx.save_for_backward(q, k, v, out, norm, cu, rng, unused)
        ctx.width = width
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, norm, cu, rng, unused = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad.contiguous(), q, k, v, out, norm, cu, cu, ctx.width, ctx.width,
            0., True, rng, unused)
        return dq, dk, dv, None, None


def document_offsets(host_ids, bos, device, *, pinned=True):
    """Force an additional boundary at the start of *every* packed lane."""
    import numpy as np
    marks = host_ids == bos
    marks[:, 0] = True
    starts = np.flatnonzero(marks)
    offsets = np.empty(len(starts)+1, dtype=np.int32)
    offsets[:-1], offsets[-1] = starts, marks.size
    host = torch.from_numpy(offsets)
    if pinned and torch.device(device).type == "cuda":
        host = host.pin_memory()
    # Do not let a temporary host allocation outlive an asynchronous DMA.
    # This transfer precedes all varlen launches for the microbatch.
    return host.to(device, non_blocking=not pinned)


@contextlib.contextmanager
def packed_attention(core, offsets):
    from unittest.mock import patch
    original = core.tile_attention

    def attention(q, k, v, is_causal, attn_mask, training=False):
        # A long run of padding BOS tokens can create thousands of one-token
        # documents. AOTriton's variable-length workspace then scales with the
        # number of starts. Retain the complete dense BOS mask on these tails.
        if (training and not is_causal and q.is_cuda and q.dtype == k.dtype == v.dtype == torch.bfloat16
                and q.size(-1) == 64 and k.size(1) * 2 == q.size(1)
                and offsets.numel() <= 16 * len(q) + 1):
            def pack(x):
                return x.transpose(1, 2).reshape(-1, x.size(1), 64).contiguous()
            out = _Flash.apply(pack(q), pack(k), pack(v), offsets, q.size(2))
            return out.view(len(q), q.size(2), q.size(1), 64).transpose(1, 2)
        return original(q, k, v, is_causal, attn_mask, training)

    with patch.object(core, "tile_attention", attention):
        yield


def _polar_batch(x, symmetric=False):
    """Five short-side iterations with FP32 statistics read directly from BF16."""
    batch, r, ld = x.shape
    coeff = x.new_empty((3, batch), dtype=torch.float32)
    a, b, c = coeff.unbind()
    n = (r * r + 2047) // 2048
    part = coeff.new_empty((batch, n))

    def combine(u, v, alpha, beta=None):
        out = torch.empty_like(u)
        size = u[0].numel() // 8
        _launch("polar_axpby8", ((size + 255) // 256, batch, 1),
                out, u, v, alpha, alpha if beta is None else beta, size, int(beta is None))
        return out

    def gram_of(z):
        if symmetric and r == 512:
            out = z.new_empty((batch, r, r))
            _launch("polar_syrk", (36, batch, 1), out, z, z.size(2), threads=128)
            return out
        return torch.bmm(z, z.mT)

    for i in range(5):
        gram = gram_of(x)
        if i == 0:
            sq = gram_of(gram) if symmetric else torch.bmm(gram, gram)
            _launch("mu_square_norm", (n, batch, 1), part, sq, r * r // 8)
            _launch("mu_coeff", batch, coeff, part, gram, n, r, 1)
            scaled = torch.empty_like(x)
            _launch("polar_scale8", ((r * ld + 2047) // 2048, batch, 1), scaled, x, a, r * ld // 8)
            x = scaled
            correction = combine(gram, sq, b, c)
            del scaled, sq
        elif i < 3:
            correction = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        else:
            _launch("mu_coeff", batch, coeff, part, gram, n, r, 0)
            correction = combine(gram, gram_of(gram) if symmetric else torch.bmm(gram, gram), b, c)
            x = combine(x, torch.bmm(correction, x), a)
            del gram, correction
            continue
        x = torch.baddbmm(x, correction, x, beta=3.4445)
        del gram, correction
    return x


class _MuonPlan:
    """Map physical parameter slices to a fixed set of padded short-side batches.

    No optimizer state is flattened or renamed. Pointers are rebuilt at each
    step because set_to_none=True and state restoration can replace storage.
    """

    def __init__(self, opt, symmetric=True):
        self.symmetric = symmetric
        import struct
        self.opt = opt
        self.layout = struct.Struct("<5Q2i4f")
        self.batches = {}
        self.items = []
        self.table = self.host = None
        for group in opt.param_groups:
            normalized, cautious = bool(group.get("normuon")), bool(group.get("cwd"))
            for p in group["params"]:
                self.items.append((p, group))
                split = group.get("split") or ((p.numel() // (p.size(-2) * p.size(-1)), *p.shape[-2:]),)
                pos = row = 0
                for copies, rows, cols in split:
                    r, s = sorted((rows, cols))
                    if r % 32 or rows * cols % 4 or p.dtype != torch.float32 or not p.is_contiguous():
                        raise ValueError(f"unsupported Muon layout {p.shape}")
                    if r == 512 and s <= 2304:
                        ld = 576 if s <= 576 else 1152 if s <= 1152 else 2304
                    else:
                        ld = (s + 31) // 32 * 32
                    batch = self.batches.setdefault((r, ld, normalized, cautious), [])
                    for _ in range(copies):
                        batch.append((p, group, pos, row, rows, cols))
                        pos += rows * cols
                        row += rows
                if pos != p.numel() or row * p.size(-1) != pos:
                    raise ValueError("incomplete Muon decomposition")

    @torch.no_grad()
    def step(self):
        # A partial step (e.g. selectively frozen layers) must not advance
        # state, apply decay or consume a stale pointer for a missing grad.
        for p, group in self.items:
            if (p.grad is None or not p.grad.is_contiguous() or p.grad.dtype != torch.float32
                    or p.grad.shape != p.shape or p.grad.device != p.device or p.grad.data_ptr() % 16
                    or group["momentum"] < .5 or not p.is_cuda):
                return self.opt.step()
        changed, pointers = [], {}
        for p, group in self.items:
            state = self.opt.state[p]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(p)
                if group.get("normuon"):
                    state["row_ema"] = p.new_zeros((*p.shape[:-1], 1))
                state["step"] = 0
            state["step"] += 1
            buf, ema = state["momentum_buffer"], state.get("row_ema")
            if (buf.shape != p.shape or buf.device != p.device or buf.dtype != p.dtype
                    or not buf.is_contiguous() or buf.data_ptr() % 16):
                raise ValueError("invalid physical momentum buffer")
            if group.get("normuon") and (ema is None or ema.shape != (*p.shape[:-1], 1)
                    or ema.device != p.device or ema.dtype != p.dtype or not ema.is_contiguous()):
                raise ValueError("invalid physical row EMA")
            changed.extend((p, buf))
            if ema is not None:
                changed.append(ema)
            pointers[p] = (p.grad.data_ptr(), buf.data_ptr(), p.data_ptr(),
                           ema.data_ptr() if ema is not None else 0)
        # One pinned upload for all five batches. Each logical Q/K head and
        # each physical expert gets its own pointer and its own norm.
        if self.host is None:
            self.host = torch.empty((sum(map(len, self.batches.values())), self.layout.size),
                                    dtype=torch.uint8, pin_memory=True)
            self.table = torch.empty_like(self.host, device=self.items[0][0].device)
        dst = self.host.numpy()
        i = 0
        for entries in self.batches.values():
            for p, group, pos, row, rows, cols in entries:
                g, buf, w, ema = pointers[p]
                lr, mu = group["lr"], group["momentum"]
                decay = lr * group["weight_decay"]
                if not group.get("cwd"):
                    decay = 1. - decay
                self.layout.pack_into(dst, i * self.layout.size,
                                      g + 4*pos, buf + 4*pos, w + 4*pos, ema + 4*row if ema else 0,
                                      0, rows, cols, lr, decay, mu, 1.-mu)
                i += 1
        # These bytes contain device addresses, not just numbers. Keep both
        # allocations owned by the plan and complete the upload before any
        # device dereference. The caller drains outstanding gradients first.
        table = self.table.copy_(self.host, non_blocking=False)
        if not torch.equal(table.cpu(), self.host):
            raise RuntimeError("Muon matrix table failed its device round-trip")
        start = 0
        for shape, entries in self.batches.items():
            n = len(entries)
            self.batch(table[start:start+n], *shape)
            start += n
        torch.autograd.graph.increment_version(changed)

    def batch(self, table, r, ld, normalized, cautious):
        batch = len(table)
        n = (r * ld + 2047) // 2048
        part = table.new_empty((batch, n), dtype=torch.float32)
        scale = part.new_empty(batch)
        x = table.new_empty((batch, r, ld), dtype=torch.bfloat16)
        tiles = (ld // 32, r // 32, batch)
        _launch("mu_momentum", (n, batch, 1), part, table)
        _launch("mu_reduce", batch, scale, part, n)
        _launch("mu_pack", tiles, x, table, scale)
        x = _polar_batch(x, self.symmetric)
        inv = scale
        if normalized:
            inv = part.new_empty((batch, ld))
            energy = torch.empty_like(inv)
            _launch("mu_rows", (ld // 32, batch, 1), inv, energy, x, table, r, ld)
            _launch("mu_ratio", batch, scale, inv, energy, table, ld)
        _launch("mu_apply", tiles, x, table, inv, scale, int(normalized), int(cautious))


class Step:
    """The same update is used by local_arena and the paired benchmark."""

    def __init__(self, model, opt, micro_b, accum, options, timer=None):
        self.model, self.opt = model, opt
        self.micro_b, self.accum = micro_b, accum
        self.options = options
        self.timer = timer
        pkg = type(model).__module__.split("_")[0]
        self.core = sys.modules[pkg + "_core"]
        self.adam_peak = sys.modules[pkg + "_optim"].ADAM_PEAK
        self.moe = sys.modules[pkg + "_moe"]
        self.last_counts = {}
        self.muon = (_MuonPlan(opt.muon, options.symmetric) if options.turbo and model.c.d == 512
                     and model.emb.weight.is_cuda else opt.muon)

    def mark(self, name):
        if self.timer is not None:
            self.timer(name)

    def micro(self, xb, yb, weight, draws=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, info = self.model.objective(xb, yb, draws=draws)
        if self.options.pass2 or self.micro_b == 12:
            torch.cuda.synchronize()
        self.mark("forward")
        (loss * weight).backward()
        if self.options.pass2 or self.micro_b == 12:
            torch.cuda.synchronize()
        self.mark("backward")
        return loss.detach(), info

    def __call__(self, x, y, factor, host_ids=None):
        token = _update_casts.set({} if self.options.pass2 and self.accum > 1 else None)
        try:
            return self._update(x, y, factor, host_ids)
        finally:
            _update_casts.reset(token)

    def _update(self, x, y, factor, host_ids):
        if x.shape != y.shape or len(x) != self.micro_b * self.accum:
            raise ValueError("the microbatches must cover the entire logical batch")
        if host_ids is not None and tuple(host_ids.shape) != tuple(x.shape):
            raise ValueError("packed host and device batch shapes must match")
        model, opt = self.model, self.opt
        for group in opt.param_groups:
            group["lr"] = factor * self.adam_peak * group["mult"]
        opt.zero_grad(set_to_none=True)
        valid = (y >= 0) & (y != self.core.BOS)
        denom = valid.sum().clamp_min(1)
        if not self.options.async_stats:
            denom = int(denom.item())
        counts, slots = {}, {}
        total = 0.0
        use_flash = self.options.flash and host_ids is not None and not getattr(model, "local_layers", ())
        cuts = None
        if use_flash and self.options.pass2:
            cuts = [document_offsets(host_ids[j:j + self.micro_b], self.core.BOS, x.device)
                    for j in range(0, len(x), self.micro_b)]
        self.mark("setup")
        for a in range(self.accum):
            index = slice(a * self.micro_b, (a + 1) * self.micro_b)
            keep = valid[index]
            weight = keep.sum()
            # Preserve the arena's FP64 reporting sum without forcing a
            # device-to-host synchronization for each loss and valid count.
            weight = (weight.double() if self.options.async_stats else float(weight.item())) / denom
            grad_weight = weight.float() if self.options.async_stats else weight
            if use_flash:
                offsets = cuts[a] if cuts else document_offsets(host_ids[index], self.core.BOS, x.device, pinned=False)
                with packed_attention(self.core, offsets):
                    loss, info = self.micro(x[index], y[index], grad_weight)
            else:
                loss, info = self.micro(x[index], y[index], grad_weight)
            total = total + (loss.double() if self.options.async_stats else float(loss.item())) * weight
            with torch.no_grad():
                for key, rec in info["moe"].items():
                    experts = len(model.layers[int(key)].experts.bias)
                    row = self.moe.histogram(rec["ids"], experts, keep)
                    counts[key] = row if key not in counts else counts[key] + row
                for key, rec in info["semantic"].items():
                    slots.setdefault(key, []).append(rec["slots"].detach())
            del info
            self.mark("histograms")
        casts = _update_casts.get()
        if casts is not None:
            casts.clear()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not self.options.async_stats:
            gnorm = float(gnorm.item())
        if self.options.pass2 or self.micro_b == 12:
            torch.cuda.synchronize()
        self.mark("clip")
        self.muon.step()
        if self.options.pass2 or self.micro_b == 12:
            torch.cuda.synchronize()
        self.mark("normuon")
        if getattr(opt, "sinkhorn", None) is not None:
            opt.sinkhorn.step()
        self.mark("sinkhorn")
        opt.adamw.step()
        self.mark("adamw")
        with torch.no_grad():
            for key, count in counts.items():
                model.layers[int(key)].experts.commit(count)
            full = {k: torch.cat(parts, dim=0) for k, parts in slots.items()}
            self.core.commit_readers(model.semantic, full, valid, True)
        if self.options.pass2 or self.micro_b == 12:
            torch.cuda.synchronize()
        self.mark("commit")
        self.last_counts = counts
        return total, gnorm
