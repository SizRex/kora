"""Local F0 / Kora v2.5 training. Pass 2 lives unchanged in rocm_fast.py.

Only the v11 dependency copies in the Dream directory are imported. The
training context owns the step-scoped BF16 cache, BOS boundaries and all
temporary dispatch overrides. The model's state_dict stays portable.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import sys
import types
from contextvars import ContextVar

sys.dont_write_bytecode = True
from rocm_kernels_pass3 import ROOT, check

DREAM = (ROOT.parents[1] / "kora_v25") if (ROOT.parents[1] / "kora_v25").is_dir() else (ROOT.parent / "kora_v25_dream")
sys.path.insert(0, str(DREAM))
os.environ.setdefault("KORA_CACHE_ONLY", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
import v11_core as core
import v11_data as data
import v11_frontier as frontier
import v11_optim
import v25_arms as arms
import v25_optim

import rocm_fast as p2

SEED = 4829
GIB = 1024**3
CHAMPION = "CUSTOM:c1+h2+h3+h5+n2+n4+g3"
MODELS = {"F0": "F0", "Champion": CHAMPION}
SCHEDULE = "065ca990fe19ae602c793e9de6993dc4ac9f8fcf880daf8eb3a6dbe3c02ff3a3"


def schedule(mib=64):
    """Same complete-document prefix and PackedSchedule as the 64 MiB P2 test."""
    directory, digest = data.generation_paths(ROOT.parent / "local_cache_v7", 256)
    tok, streams, _, _, _ = data.read_generation(directory, digest, 256)
    check(mib in (64, 256), "expected the 64 MiB prefix or the complete local cache")
    if mib < 256:
        lengths = np.array(list(map(len, data.byte_table(tok))), dtype=np.int64)
        for domain, docs in streams.items():
            n, goal = 0, (mib << 20) * data.MIX[domain] // 100
            for i, doc in enumerate(docs):
                n += int(lengths[doc].sum())
                if n >= goal:
                    streams[domain] = docs[: i + 1]
                    break
    s = data.PackedSchedule(streams, batch=12, context=1024, seed=SEED)
    if mib == 64:
        check(
            s.sha256 == SCHEDULE and s.steps == 1372 and s.tokens == 16576137,
            ("Pass 2 schedule mismatch", s.sha256, s.steps, s.tokens),
        )
    s.cache_digest, s.mib = digest, mib
    return s


def factor(step, total):
    warm = max(1, min(total // 3, max(50, round(0.03 * total))))
    return min(1.0, step / warm) * (
        0.55 + 0.45 * math.cos(math.pi * max(0, step - warm) / max(1, total - warm))
    )


def prepare_device(cap=13.5):
    torch.set_num_threads(6)
    prop = torch.cuda.get_device_properties(0)
    check(
        torch.__version__.startswith("2.9.1+rocm7.2.1")
        and torch.version.hip
        and prop.gcnArchName.split(":")[0] == "gfx1100"
        and "7900 XTX" in prop.name
        and 0 < cap <= 13.5,
        (torch.__version__, prop),
    )
    torch.cuda.set_per_process_memory_fraction(cap * GIB / prop.total_memory)
    free, total = torch.cuda.mem_get_info()
    check(free > (cap + 1) * GIB, ("insufficient free VRAM", free / GIB))
    return dict(
        device=prop.name,
        arch=prop.gcnArchName,
        torch=str(torch.__version__),
        hip=torch.version.hip,
        gpu_bytes=total,
        free_gib=free / GIB,
        cap_gib=cap,
    )


def model_and_optimizer(name, device):
    dev = torch.device(device)
    model = arms.build_v25_model(MODELS[name], seed=SEED).train().to(dev)
    check(sum(p.numel() for p in model.parameters()) == 103823888, "parameter count")
    opt = v11_optim.optimizer(model, dev) if name == "F0" else v25_optim.build_v25_optimizer(model, dev)
    return model, opt


def backout(model, x, bank):
    left, right = x.unbind(-2)
    # Group both beta edges before accumulating gradients from another stripe.
    beta = model.backout_beta.view_as(model.backout_beta)
    h = beta * left + (1.0 - beta) * right
    rms = h.float().square().mean(-1, keepdim=True).add(1.0e-5).sqrt()
    return h - rms * (model.backout_lam.view(1, 1, 3, 1) * bank[..., 1:4, :]).sum(-2)


def bridge(model, ids, rel, allowed, draws, labels=None):
    """P2 two-stream path with G3 taps taken BEFORE the depth reads."""
    a, b = core.history_ids(ids, None)
    rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
    x = model.emb(ids)
    mem = model.memory(a, b, ids, None if draws is None else draws[0])
    info = dict(semantic={}, depth={}, moe={}, address_replays=0)
    value0 = bank = None
    x = frontier.seed_streams(x, model.streams).contiguous()
    before = frontier.read_streams(x)
    body = p2._bridge_body
    if labels is not None and model._entry:
        from rocm_trunk_pass3 import bridge_body as body
    for i, block in enumerate(model.layers):
        h = before
        if i % model.c.depth_stride == 0:
            anchor = F.rms_norm(h.float(), (model.c.d,), eps=1.0e-5).unsqueeze(-2)
            bank = anchor if bank is None else torch.cat((bank, anchor), -2)
        route = None
        if i:
            route = model.depth[str(i)]
            if labels is not None and model._depth_accumulation:
                from rocm_trunk_pass3 import Depth

                h, info["depth"][str(i)], bank = Depth.apply(
                    h, bank, route.query, route.identity_logit, False
                )
            else:
                h, info["depth"][str(i)] = route(h, bank)
        if i in model.c.static_layers:
            h = model.memory.inject(h, mem, model.c.static_layers.index(i))
        if str(i) in model.semantic:
            detail = {}
            h = model.semantic[str(i)](h, detail, model.bank, None, str(i), None, ids, None)
            info["semantic"][str(i)] = detail
        x, value0, details, before = body(
            block, x, rope, allowed, i, value0, route, rel, h.contiguous(), before
        )
        if details is not None:
            info["moe"][str(i)] = details
    if model.has_backout:
        before = backout(model, x, bank)
    h = model.final(before)
    draw = None if draws is None else draws[1]
    if labels is None:
        info["pointer"] = model.pointer(h, ids, a, b, allowed, None, draw)
    else:
        import rocm_copy_pass3 as copy

        info["pointer"] = copy.pointer(model.pointer, h, ids, a, b, rel, labels, draw, tile=model._copy_tile)
    return h, info


def champion_features(
    self,
    ids,
    cache=None,
    isolated=None,
    stable_decode=False,
    addresses_only=False,
    prepared=None,
    *,
    trial=False,
    draws=None,
):
    if (
        not self.training
        or cache is not None
        or not ids.is_cuda
        or trial
        or addresses_only
        or stable_decode
        or ids.ndim != 2
        or not 0 < ids.size(1) <= self.c.context
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
    ):
        return self._plain_features(
            ids,
            cache=cache,
            isolated=isolated,
            stable_decode=stable_decode,
            addresses_only=addresses_only,
            prepared=prepared,
            trial=trial,
            draws=draws,
        )
    rel, allowed = prepared if prepared is not None else core.masks(ids, None, isolated)
    return bridge(self, ids, rel, allowed, draws)


def reference_checkpoint(model):
    """Bound only the eager and strict B12 controls. No RNG in these blocks."""
    from torch.utils.checkpoint import checkpoint

    for i in model.sites:
        layer = model.layers[i]
        original = layer.forward

        def run(*args, fn=original, **kwargs):
            return checkpoint(fn, *args, **kwargs, use_reentrant=False, preserve_rng_state=False)

        layer.forward = run


def dual_witness(self, score, legal, confirmed, cache):
    # N4 also differentiates lift through u_cmp. Use the differentiable "extra"
    # output with unit trust, then multiply by the actual trust outside the op.
    if not self.training or cache is not None or not score.is_cuda or score.size(-1) > 1024:
        return type(self).forward(self, score, legal, confirmed, cache)
    updated, lift, _ = p2._Witness.apply(
        score.contiguous(), legal, confirmed, self.credit, torch.ones_like(self.trust)
    )
    return updated, self.trust * lift, lift


def configure(model, preset, b, *, checkpoint=False):
    if preset == "eager":
        options = p2.Options(rms=False, async_stats=False)
    elif preset == "strict":
        options = p2.fast_options(b, exact=True)
    elif preset in ("p2", "p3"):
        options = p2.fast_options(b)
    else:
        raise ValueError(preset)
    if preset != "eager":
        # ModuleList itself is never callable. Bind each actual N4 Witness.
        dual = model.has_dual_copy and options.witness
        p2.configure(model, dataclasses.replace(options, witness=False) if dual else options)
        if dual:
            for witness in model.pointer.witness:
                witness.forward = types.MethodType(dual_witness, witness)
        if model.has_backout and options.interlayer:
            model.features = types.MethodType(champion_features, model)
    if checkpoint:
        check(preset in ("eager", "strict"), "checkpoint is only for reference runs")
        reference_checkpoint(model)
    if preset == "strict":
        # Reuse only the two new operations whose contract is bit-for-bit
        # identical to the eager training path on this wheel.
        import rocm_copy_pass3 as copy
        import rocm_kernels_pass3 as hip

        hip.module()
        model.memory.forward = types.MethodType(copy.static_memory, model.memory)
        for layer in model.layers:
            layer.mlp = types.MethodType(strict_mlp, layer)
    if preset == "p3":
        configure_pass3(model, options)
        if b == 12 and model._joint:
            for layer in model.layers:
                layer._qkv_grad_rows = 2048
    return options


def strict_mlp(self, z):
    from rocm_trunk_pass3 import Square

    up = self.up(z)
    if (
        self.training
        and up.is_cuda
        and up.dtype == torch.bfloat16
        and up.is_contiguous()
        and up.numel() % 8 == 0
        and up.numel() <= 12288 * 2304
    ):
        return self.down(Square.apply(up))
    return self.down(F.relu(up).square())


def pass3_objective(self, x, y, isolated=None, prepared=None, *, trial=False, draws=None):
    if (
        not self.training
        or not x.is_cuda
        or trial
        or prepared is not None
        or isolated is not None
        or not torch.is_grad_enabled()
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
        or not 1 <= x.size(1) <= 1024
    ):
        return self._p3_original_objective(x, y, isolated, prepared, trial=trial, draws=draws)
    import rocm_copy_pass3 as copy

    offsets = _packed_offsets.get()
    if self._native_gqa and x.size(1) % 64 == 0:
        from attention_pass3 import spans

        bounds = spans(x)
        rel = (torch.arange(x.numel(), device=x.device) - bounds[:, 0]).view_as(x)
        allowed = Packed(None, bounds)
    elif offsets is not None and offsets.numel() <= 16 * len(x) + 1:
        col = torch.arange(x.size(1), device=x.device)
        rel = col - torch.where(x == core.BOS, col, 0).cummax(1).values
        allowed = Packed(offsets)
    else:
        # Keep the regular mask when no verified host document boundaries exist.
        rel, allowed = core.masks(x, None, None)
    labels = y.masked_fill(y == core.BOS, -100)
    h, info = bridge(self, x, rel, allowed, draws, labels)
    anchor = self.anchor_buf if hasattr(self, "anchor_buf") else h.new_tensor(self.anchor)
    loss, parts = copy.linear_ce(
        h, self.emb.weight[: core.V], labels, info["pointer"], anchor, self.c.z_loss, self._ce_tile
    )
    info.update(loss_parts=parts, draft_losses=loss.new_empty(0))
    return loss, info


_packed_offsets = ContextVar("p3_packed_offsets", default=None)


@dataclasses.dataclass
class Packed:
    offsets: torch.Tensor | None
    bounds: torch.Tensor | None = None


@contextlib.contextmanager
def packed_attention(core_module, offsets):
    token = _packed_offsets.set(offsets)
    try:
        yield
    finally:
        _packed_offsets.reset(token)


def packed_qkv(self, z, rope, allowed, cache, i, value0, route):
    if not isinstance(allowed, Packed):
        return p2._qkv_attention(self, z, rope, allowed, cache, i, value0, route)
    if z.size(0) == 12 and i == 0:
        torch.cuda.synchronize()
    q, k, v = p2._project_qkv(self, z, rope, value0, route)
    if i == 0:
        value0 = v

    def layout(t):
        return t.transpose(1, 2).reshape(-1, t.size(1), 64).contiguous()

    if allowed.bounds is None:
        out = p2._Flash.apply(layout(q), layout(k), layout(v), allowed.offsets, z.size(1))
    else:
        from attention_pass3 import Attention

        out = Attention.apply(layout(q), layout(k), layout(v), allowed.bounds)
    return out.view(*z.shape[:2], 8, 64), value0


def configure_pass3(model, options):
    import rocm_copy_pass3 as copy
    import rocm_kernels_pass3 as hip

    hip.module()
    check(
        model.v25_flags in (frozenset(), arms.resolve_arm(CHAMPION)[1])
        and not model.local_layers
        and not model.k
        and model.streams == 2,
        "only F0 and Champion are qualified",
    )
    model._p3_original_objective = model.objective
    import semantic_pass3 as semantic

    for reader in model.semantic.values():
        reader.scores = types.MethodType(semantic.scores, reader)
        reader.forward = types.MethodType(semantic.forward, reader)
    model._depth_accumulation = True
    model._joint = True
    model._native_gqa = True
    model._entry = True
    model._squared_experts = True
    model._copy_tile = copy.COPY_TILE
    model._ce_tile = copy.CE_TILE
    model.objective = types.MethodType(pass3_objective, model)
    model.memory.forward = types.MethodType(copy.static_memory, model.memory)
    for layer in model.layers:
        layer.attention = types.MethodType(packed_qkv, layer)
        layer._gated_qkv = True


def eval_dispatch(original, model):
    """Fixed FP32 GEMM row count in evaluation, even when future tokens
    change the expert histogram. Bound the scratch to at most 512 tokens.
    """

    def dispatch(x, ids, up, down, path, *, capacity=None, trial=False, **kwargs):
        if (
            model.training
            or torch.is_grad_enabled()
            or not x.is_cuda
            or trial
            or torch.is_autocast_enabled("cuda")
            or path != "tiled"
        ):
            return original(x, ids, up, down, path, capacity=capacity, trial=trial, **kwargs)
        # A compact rank also depends on *previous* documents. Use the
        # original token row as the padded slot in every physical expert.
        values = []
        for j in range(0, len(x), 512):
            z, which = x[j : j + 512], ids[j : j + 512]
            position = torch.arange(len(z), device=z.device)[:, None]
            slot = which * len(z) + position
            work = z.new_zeros((len(up) * len(z), z.size(1)))
            work.index_copy_(0, slot.reshape(-1), z.repeat_interleave(2, dim=0))
            act = torch.bmm(work.view(len(up), len(z), -1), up.mT)
            out = torch.bmm(F.relu(act).square(), down.mT)
            values.append(out.flatten(0, 1).index_select(0, slot.flatten()).view(len(z), 2, -1))
        counts = sys.modules["v11_moe"].histogram(ids, len(up))
        return (
            torch.cat(values),
            counts,
            counts.new_zeros((), dtype=torch.bool),
            counts.new_tensor(len(up) * len(x)),
        )

    return dispatch


class TrainingStep(p2.Step):
    """A complete update, including H3 and one commit per logical batch."""

    def __init__(self, model, opt, b, accum, options, preset):
        super().__init__(model, opt, b, accum, options)
        self.preset, self.draws = preset, None
        self.on_gradients = None
        if preset == "p3":
            import rocm_optim_pass3 as optim

            self.muon = optim.MuonPlan(opt.muon)
            check(len(self.muon.batches) == 5, "expected five polar groups")

    @contextlib.contextmanager
    def execute(self):
        from unittest.mock import patch

        with contextlib.ExitStack() as stack:
            stack.enter_context(p2.execution(self.model, self.options))
            if self.preset == "p3":
                from v11_semantic import Semantic

                import rocm_optim_pass3 as optim
                import semantic_pass3

                stack.enter_context(
                    patch.object(Semantic, "select", semantic_pass3.selector(Semantic.select))
                )
                stack.enter_context(
                    patch.object(self.moe, "dispatch", eval_dispatch(self.moe.dispatch, self.model))
                )
                from rocm_trunk_pass3 import SquaredExperts, router

                stack.enter_context(
                    patch.object(self.moe, "selection", router(self.moe.selection, self.model))
                )
                if self.model._squared_experts:
                    stack.enter_context(patch.object(p2, "_Grouped", SquaredExperts))
                stack.enter_context(patch.object(p2, "packed_attention", packed_attention))
                stack.enter_context(
                    patch.object(self.opt.sinkhorn, "step", lambda: optim.balanced_step(self.opt.sinkhorn))
                )
            yield

    def micro(self, xb, yb, weight, draws=None):
        if self.draws is not None:
            draws = next(self.draws)
        joint = self.preset == "p3" and xb.shape == (12, 1024) and self.model._joint
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=not joint):
            if joint:
                from batch_pass3 import objective

                loss, info = objective(self.model, xb, yb, draws)
            else:
                loss, info = self.model.objective(xb, yb, draws=draws)
        torch.cuda.synchronize()
        self.mark("forward")
        (loss * weight).backward()
        torch.cuda.synchronize()
        self.mark("backward")
        return loss.detach(), info

    def mark(self, name):
        if name == "histograms" and self.on_gradients:
            self.on_gradients(self.model)
        super().mark(name)

    def run(self, x, y, host, step, total, *, draws=None):
        check(
            x.shape == y.shape
            and x.ndim == 2
            and x.shape == host.shape
            and x.dtype == y.dtype == torch.long
            and x.device == y.device
            and x.is_cuda
            and 1 <= step <= total
            and 0 < x.size(1) <= 1024,
            "invalid training input",
        )
        if self.model.has_skiphash:
            arms.set_reg_anneal(self.model, step / total, start=0.80)
        self.draws = iter(draws) if draws is not None else None
        try:
            return self(x, y, factor(step, total), host)
        finally:
            self.draws = None


def make(name, preset, b=6, *, accum=None, checkpoint=False):
    check(b in (2, 6, 12) and (accum or 12 // b) * b <= 12, "invalid local batch")
    model, opt = model_and_optimizer(name, "cuda")
    options = configure(model, preset, b, checkpoint=checkpoint)
    return TrainingStep(model, opt, b, accum or 12 // b, options, preset)
