"""Local F5, F6 and v9 T0+D2 extensions. The CLI and CPU audit live in run_mobius_t0d2."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "kora_v23"))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import local_arena as arena
import rocm_fast as fast
import v9_core
import v9_models
import v9_optim

moe = arena.v11_moe
d2 = arena.v11_optim
F0 = arena.NAMES[0]
F5 = "F5_MobiusPool"
F6 = "F6_SignedMobius"
T0 = "T0_D2_Control"
VANILLA = v9_models.VANILLA
ARMS = (T0, F5, F6)
PAIRS = ((2, 9), (3, 8), (4, 7), (5, 6))
SEED = 4829
K = 2
SIGNED_EPS = 0.01
SIGNED_GAIN = 1.10


def twist(x, inverse=False):
    """J = [0 I; -I 0]. J^T = -J. Only the routed branch changes coordinates."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a) if inverse else (b, -a), dim=-1)


def signed_coefficients(logits):
    """Analytic, bounded coefficients before the discrete support selection.

    Use all logits in the RMS. There is no abs kink, selected-set denominator,
    or gradient through a cutoff margin. The effective coefficient is K*w.
    """
    rms = (logits.square().mean(-1, keepdim=True) + SIGNED_EPS**2).sqrt()
    return (SIGNED_GAIN / K) * (logits / rms).tanh()


def signed_selection(logits, bias):
    """Smooth signed coefficients with deterministic, detached top-two selection."""
    score = logits.detach().abs() + bias.detach()
    best = score.argmax(-1, keepdim=True)
    rest = score.scatter(-1, best, -torch.inf)
    second = rest.argmax(-1, keepdim=True)
    ids = torch.cat((best, second), -1)
    third = rest.scatter(-1, second, -torch.inf).amax(-1)
    margin = score.gather(-1, second).squeeze(-1) - third
    return ids, signed_coefficients(logits).gather(-1, ids), margin


def _reference_logits(x, weight):
    # Fixed rows keep router reductions stable across CPU prefill and decode.
    rows = F.pad(x, (0, 0, 0, -len(x) % 16)).view(-1, 16, x.size(-1))
    return torch.bmm(rows, weight.T.expand(len(rows), -1, -1)).reshape(-1, len(weight))[:len(x)]


class _Site(nn.Module):
    returning = False
    signed = False

    def __init__(self, base):
        super().__init__()
        self.path, self.capacity = base.path, base.capacity

    def forward(self, z, shared, *, trial=False):
        shape, d = z.shape[:-1], z.size(-1)
        x = z.reshape(-1, d)
        ref = not self.training and not torch.is_grad_enabled() and not x.is_cuda and x.dtype == torch.float32
        if self.signed:
            with torch.autocast(x.device.type, enabled=False):
                weight = self.router.weight.float()
                logits = _reference_logits(x, weight) if ref else F.linear(x.float(), weight)
                ids, coeff, margin = signed_selection(logits, self.bias)
        else:
            ids, coeff, margin = moe.selection(x, self.router.weight, self.bias, reference=ref)
        path = "exact" if self.path == "tiled" and not self.training and not x.is_cuda else self.path
        if path not in ("exact", "tiled", "all"):
            raise ValueError("use exact, tiled or CPU all-expert census")
        # Resolve dispatch dynamically so the scoped rocm_fast.execution override is honored.
        values, counts, overflow, work = moe.dispatch(
            twist(x) if self.returning else x, ids, self.up, self.down, path,
            capacity=self.capacity, trial=trial, reference=ref,
        )
        routed = (K * (coeff.unsqueeze(-1) * values.float()).sum(1)).reshape(*shape, d)
        if self.returning:
            routed = twist(routed, inverse=True)
        shared = shared.float()
        with torch.no_grad():
            details = dict(
                ids=ids.view(*shape, K), probs=coeff.detach().view(*shape, K),
                margin=margin.view(*shape), counts=counts, overflow=overflow, work=work,
                shared_ms=shared.detach().square().mean(-1),
                routed_ms=routed.detach().square().mean(-1),
            )
            if self.signed:
                # The signed coefficients are not probabilities. Keep both for diagnostics.
                details["signed_weights"] = details["probs"]
                details["probs"] = details["signed_weights"].abs()
        return shared + routed, details

    @torch.no_grad()
    def after_step(self, ids, valid):
        self.commit(moe.histogram(ids, len(self.bias), valid))


def _widen(router, offset, seed):
    n, d = router.weight.shape
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        expanded = nn.Linear(d, 2 * n, bias=False)
        nn.init.normal_(expanded.weight, std=0.001)
        expanded.weight[offset:offset+n].copy_(router.weight)
    return expanded


def _center_clamp(x):
    return (x - x.mean(-1, keepdim=True)).clamp(-6, 6)


class PoolSite(_Site):
    """The early site is the only registered owner of a pair's physical bank."""

    def __init__(self, left, right, seed):
        super().__init__(left)
        with torch.no_grad():
            self.up = nn.Parameter(torch.cat((left.up, right.up)))
            self.down = nn.Parameter(torch.cat((left.down, right.down)))
        self.router = _widen(left.router, 0, seed)
        n = len(self.up)
        self.register_buffer("pool_bias", torch.zeros(n))
        self.register_buffer("pool_ema", torch.zeros(n))
        self.register_buffer("layer_ema", torch.zeros(2, n))
        self.register_buffer("layer_bias", torch.zeros(2, n))
        self.register_buffer("rescue", torch.zeros(2, n))
        self._pending = None

    @property
    def bias(self):
        return self.layer_bias[0]

    @property
    def ema(self):
        return self.layer_ema[0]

    def commit(self, counts):
        if self.training:
            self._accept(0, counts)

    @torch.no_grad()
    def _accept(self, side, counts):
        # rocm_fast.Step delivers one valid-token histogram per site after the
        # optimizer. Never consume a partial pair or feed current examples back.
        if self._pending is None:
            self._pending = (side, counts.detach().clone())
            return
        other, first = self._pending
        self._pending = None
        if other == side:
            raise RuntimeError("duplicate side of a mirror pair")
        c = torch.stack((first, counts) if side else (counts, first)).float()
        totals = c.sum(-1, keepdim=True)
        active = (totals > 0).all()
        relative = c.size(1) * c / totals.clamp_min(1)
        pool_error = (relative.mean(0) - 1).clamp(-1, 4)
        pooled = self.pool_ema.lerp(pool_error, 0.15)
        local = self.layer_ema.lerp(relative - 1, 0.15)
        bias = _center_clamp(self.pool_bias - 0.025 * torch.tanh(2 * pooled))
        # A leaky deficit correction is bounded by 0.0125 / (1 - 0.75) = 0.05.
        # It decays once the site returns to a quarter of uniform or above.
        rescue = 0.75 * self.rescue + 0.0125 * (1 - 4 * relative).relu()
        surcharge = 0.025 * torch.tanh((local - 1).relu())
        effective = _center_clamp(bias[None, :] + rescue - surcharge)
        for dst, src in ((self.pool_bias, bias), (self.pool_ema, pooled),
                         (self.layer_ema, local), (self.layer_bias, effective), (self.rescue, rescue)):
            dst.copy_(torch.where(active, src, dst))


class ReturnSite(_Site):
    returning = True

    def __init__(self, base, owner, seed):
        super().__init__(base)
        # One owner in modules(), state_dict() and .to(). Resolve the current
        # parameter through that owner even if PyTorch replaced it on transfer.
        object.__setattr__(self, "_owner", owner)
        self.router = _widen(base.router, len(base.up), seed)

    @property
    def up(self):
        return self._owner.up

    @property
    def down(self):
        return self._owner.down

    @property
    def bias(self):
        return self._owner.layer_bias[1]

    @property
    def ema(self):
        return self._owner.layer_ema[1]

    def commit(self, counts):
        if self.training:
            self._owner._accept(1, counts)


class SignedSite(_Site):
    signed = True

    def __init__(self, base):
        super().__init__(base)
        self.up, self.down, self.router = base.up, base.down, base.router
        self.register_buffer("bias", base.bias)
        self.register_buffer("ema", base.ema)

    @torch.no_grad()
    def commit(self, counts):
        if not self.training:
            return
        c = counts.float()
        total = c.sum()
        relative = (len(c) * c / total.clamp_min(1) - 1).clamp(-1, 4)
        ema = self.ema.lerp(relative, 0.15)
        bias = _center_clamp(self.bias - 0.00625 * torch.tanh(2 * ema))
        self.ema.copy_(torch.where(total > 0, ema, self.ema))
        self.bias.copy_(torch.where(total > 0, bias, self.bias))


def build_model(name, seed=SEED):
    if name in (T0, VANILLA):
        torch.manual_seed(seed)
        model = v9_models.Model(VANILLA)
        if name == T0:
            # Only optimizer policy flags change. Keep the v9 name, class, loss and MTP.
            model.balanced = model.normuon = model.cwd = True
    elif name in (F0, F5, F6):
        model = arena.build_model(F0, seed)
        if tuple(model.sites) != tuple(range(2, 10)) or model.k or moe.TOP_K != K:
            raise RuntimeError("unexpected frozen E4 layout")
        if name == F5:
            for a, b in PAIRS:
                left, right = model.layers[a].experts, model.layers[b].experts
                pool = PoolSite(left, right, seed + 5100 + a)
                model.layers[a].experts = pool
                model.layers[b].experts = ReturnSite(right, pool, seed + 5100 + b)
        if name == F6:
            for i in model.sites:
                model.layers[i].experts = SignedSite(model.layers[i].experts)
        model.configure_dispatch("tiled")
    else:
        raise ValueError(f"unknown arm {name}")
    model.arena_name = name
    return model


def optimizer(model):
    dev = model.emb.weight.device
    if model.arena_name == VANILLA:
        opt = v9_optim.optimizer(model, dev)
    else:
        adam, muon = d2.partition(model)
        if model.arena_name == T0:
            # The frozen helper expects Engram tables. T0 has only one tied vocabulary.
            tied = model.emb.weight
            for group in adam:
                group["params"] = [p for p in group["params"] if p is not tied]
            adam = [g for g in adam if g["params"]]
            balanced = [dict(group="tied_vocab", params=[tied], mult=1.0, lr=d2.ADAM_PEAK,
                             weight_decay=0.0, gamma=d2.SINK_GAMMA)]
        else:
            balanced = d2.sink_groups(model, adam)
        opt = d2.HybridOptimizer(adam, muon, dev, balanced)
    check_ownership(model, opt)
    return opt


def check_ownership(model, opt):
    params = list(model.parameters())
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in params}:
        raise RuntimeError("duplicate or missing optimizer parameter")
    if len({p.data_ptr() for p in params}) != len(params):
        raise RuntimeError("distinct parameters alias the same address")
    muon = {id(p): g for g in opt.muon.param_groups for p in g["params"]}
    if model.arena_name != VANILLA:
        if not all(g["normuon"] and g["cwd"] for g in opt.muon.param_groups):
            raise RuntimeError("NorMuon or CWD disabled")
        for layer in model.layers:
            if (muon[id(layer.q.weight)]["split"] != ((8, 64, 512),)
                    or muon[id(layer.kv.weight)]["split"] != ((4, 64, 512), (1, 256, 512))):
                raise RuntimeError("incorrect Q/K/V partition")
        group = opt.sinkhorn.param_groups[0]
        if (group["params"][0] is not model.emb.weight or len(group["params"]) != 1
                or (group["gamma"], d2.BALANCE_K, d2.BALANCE_TAU) != (0.98, 11, 0.001)
                or group["weight_decay"] or group["mult"] != 1.0):
            raise RuntimeError("unexpected tied vocabulary update")
        if model.arena_name == T0 and len(opt.sinkhorn.param_groups) != 1:
            raise RuntimeError("T0 has no static tables")
    if model.arena_name == F5:
        for i, j in PAIRS:
            left, right = model.layers[i].experts, model.layers[j].experts
            for name, shape in (("up", (24, 576, 512)), ("down", (24, 512, 576))):
                p = getattr(left, name)
                if (p is not getattr(right, name) or p.shape != shape
                        or id(p) not in muon or muon[id(p)]["shape"] != shape):
                    raise RuntimeError(f"pool {i}/{j} {name} lost its physical owner")
    return dict(unique_tensors=len(ids), duplicates=0, muon_tensors=len(muon),
                adamw_tensors=sum(len(g["params"]) for g in opt.adamw.param_groups),
                sinkhorn_tensors=len(ids) - len(muon) - sum(len(g["params"]) for g in opt.adamw.param_groups))


def configure(model, options):
    if model.vanilla:
        # The v9 block has no .experts, pointer, Canon or depth control.
        options = dataclasses.replace(options, witness=False, controls=False, native_depth=False,
                                      depth=False, canon=False, hc=False, bag=False,
                                      dispatch="tiled", tile=0)
    else:
        options = fast.for_model(model, options)
        if model.arena_name == F5 and options.dispatch == "native":
            # Bound the increase in padding from 24 choices at B6.
            options = dataclasses.replace(options, tile=max(128, options.tile // 2))
    fast.configure(model, options)
    return options


@contextlib.contextmanager
def execution(model, options):
    if not model.vanilla:
        with fast.execution(model, options):
            yield
        return
    # rocm_fast.execution expects a sibling MoE module. v9 has none. Bind
    # the same CE and polar kernels to their real, separate owners instead.
    original = v9_core.chunked_ce

    def ce(hidden, weight, labels, chunk=512, confidence=True, *, z_loss=None):
        if (model.training and hidden.is_cuda and torch.is_grad_enabled()
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and weight.size(0) == v9_core.V and labels.dtype == torch.long
                and labels.shape == hidden.shape[:-1]):
            if options.ce == "hip":
                return fast.hip_ce(hidden, weight, labels, options.chunk, confidence, z_loss)
            if options.ce == "direct":
                return fast.direct_ce(v9_core, hidden, weight, labels, options.chunk, confidence, z_loss)
        return original(hidden, weight, labels, chunk, confidence, z_loss=z_loss)

    with contextlib.ExitStack() as stack:
        if options.ce != "checkpoint":
            stack.enter_context(patch.object(v9_core, "chunked_ce", ce))
        if options.polar:
            owner = v9_optim if model.arena_name == VANILLA else d2
            stack.enter_context(patch.object(owner, "polar5", functools.partial(fast._polar5, owner, owner.polar5)))
        yield


@contextlib.contextmanager
def _dense_attention(host_ids, device, enabled):
    if not enabled:
        yield
        return
    offsets = fast.document_offsets(host_ids, v9_core.BOS, device)
    # v9.tile_attention predates the training keyword. Bridge both directions,
    # including the heavy-padding fallback, without changing any v9 file.
    original = v9_core.tile_attention

    def fallback(q, k, v, is_causal, attn_mask, training=False):
        return original(q, k, v, is_causal, attn_mask)

    bridge = SimpleNamespace(tile_attention=fallback)
    with fast.packed_attention(bridge, offsets):
        with patch.object(v9_core, "tile_attention", functools.partial(bridge.tile_attention, training=True)):
            yield


def _amp(x):
    return torch.autocast("cuda", dtype=torch.bfloat16) if x.is_cuda else contextlib.nullcontext()


def dense_piece(model, x, y, prepared, draft_y, n, nd):
    """The two v9 sums have different logical denominators, especially on the padded tail."""
    h, _ = model.features(x, prepared=prepared)
    weight = model.emb.weight[:v9_core.V]
    chunk, z = model.c.chunk_tokens, model.c.z_loss
    main, _, penalty = v9_core.likelihood(h, weight, y, None, chunk, z_loss=z)
    draft = model.drafts(h, x, prepared)[0]
    ce, _, dz = v9_core.chunked_ce(draft, weight, draft_y, chunk, False, z_loss=z)
    return (main + penalty).sum() / n + model.c.mtp_weight * ((ce.sum() + dz.sum()) / nd)


class DenseStep:
    def __init__(self, model, opt, micro_b, accum, options):
        self.model, self.opt, self.options = model, opt, options
        self.micro_b, self.accum = micro_b, accum
        self.last_counts = {}

    def __call__(self, x, y, factor, host_ids=None):
        if x.shape != y.shape or len(x) != self.micro_b * self.accum:
            raise ValueError("incomplete logical batch")
        if host_ids is not None and tuple(host_ids.shape) != tuple(x.shape):
            raise ValueError("inconsistent packed host input")
        for g in self.opt.param_groups:
            g["lr"] = factor * d2.ADAM_PEAK * g["mult"]
        self.opt.zero_grad(set_to_none=True)
        y = y.masked_fill(y == v9_core.BOS, -100)
        rel, allowed = v9_core.masks(x, None, None)
        draft_y = v9_models.draft_targets(y, rel, 1)
        n, nd = (y >= 0).sum().clamp_min(1), (draft_y >= 0).sum().clamp_min(1)
        total = 0.0
        for start in range(0, len(x), self.micro_b):
            ix = slice(start, start + self.micro_b)
            packed = self.options.flash and x.is_cuda and host_ids is not None
            with _dense_attention(host_ids[ix] if packed else None, x.device, packed):
                with _amp(x):
                    loss = dense_piece(self.model, x[ix], y[ix], (rel[ix], allowed[ix]), draft_y[ix], n, nd)
                loss.backward()
                total = total + loss.detach().double()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        return total, norm


class _CPUStep(fast.Step):
    """Use the production accumulation, clipping, optimization and load commits without CUDA AMP."""

    def micro(self, xb, yb, weight, draws=None):
        loss, info = self.model.objective(xb, yb, draws=draws)
        (loss * weight).backward()
        return loss.detach(), info


def make_step(model, opt, micro_b, accum, options):
    cls = DenseStep if model.vanilla else fast.Step if model.emb.weight.is_cuda else _CPUStep
    return cls(model, opt, micro_b, accum, options)



# CPU qualification -----------------------------------------------------------

def _require(ok, message):
    if not ok:
        raise AssertionError(message)


def _nonzero_norms(tensors, label):
    values = {k: float(p.detach().norm()) if p is not None else 0.0 for k, p in tensors.items()}
    bad = [k for k, v in values.items() if not (math.isfinite(v) and v > 0)]
    _require(not bad, f"{label} missing, zero or nonfinite: {bad}")
    return min(values.values()), max(values.values())


def _check_gradients(model):
    named = dict(model.named_parameters())
    grad = {n: p.grad for n, p in named.items()}
    low, high = _nonzero_norms(grad, "gradient")
    heads = {}
    routers, experts = {}, {}
    for i, block in enumerate(model.layers):
        heads.update({f"{i}.Q.{h}": g for h, g in enumerate(block.q.weight.grad.view(8, 64, 512))})
        k, v = block.kv.weight.grad.chunk(2)
        heads.update({f"{i}.K.{h}": g for h, g in enumerate(k.view(4, 64, 512))})
        heads[f"{i}.V"] = v
        site = getattr(block, "experts", None)
        if site is not None:
            routers.update({f"{i}.R.{j}": g for j, g in enumerate(site.router.weight.grad)})
            if not isinstance(site, ReturnSite):
                for key in ("up", "down"):
                    experts.update({f"{i}.{key}.{j}": g for j, g in enumerate(getattr(site, key).grad)})
    stat = dict(tensors=len(named), nonzero_finite=len(grad), min_norm=low, max_norm=high,
                q_heads=96, k_heads=48, v_blocks=12,
                q_k_v_min_norm=_nonzero_norms(heads, "Q/K/V")[0])
    if experts:
        _nonzero_norms(routers, "router row")
        stat.update(expert_matrices=len(experts),
                    expert_matrix_min_norm=_nonzero_norms(experts, "expert matrix")[0],
                    router_rows=len(routers), router_rows_with_gradient=sum(bool(g.any()) for g in routers.values()),
                    min_router_tensor_norm=min(float(p.norm()) for n, p in grad.items() if ".router." in n))
    return stat


def _load_summary(counts):
    c = counts.double()
    p = c / c.sum()
    return dict(counts=counts.tolist(), dead=int((c == 0).sum()), min=int(c.min()), max=int(c.max()),
                max_over_mean=float(c.max() / c.mean()), top_two_share=float(p.topk(2).values.sum()),
                effective_experts=float(p.square().sum().reciprocal()))


def _pool_sentinels(model, opt):
    """Predict selected first updates without mutating parameters or optimizer state.

    Preserve the physical matrix batch for polar5. A four-matrix slice changes
    CPU reduction order, which can flip the sign of a near-zero CWD decision.
    Only the independent reference changes, never the trained update or tolerance.
    """
    predicted = {}
    owners = {id(getattr(model.layers[a].experts, key)): (a, key)
              for a, _ in PAIRS for key in ("up", "down")}
    ix = [0, 11, 12, 23]
    for group in opt.muon.param_groups:
        params = [p for p in group["params"] if p.grad is not None]
        if not any(id(p) in owners for p in params):
            continue
        mu = group["momentum"]
        grads = [matrix for p in params for matrix in p.grad.unbind()]
        buffers = [torch.zeros_like(g).lerp_(g, 1 - mu) for g in grads]
        look = torch.stack([g.lerp(buf, mu) for g, buf in zip(grads, buffers, strict=True)])
        ema = look.new_zeros((*look.shape[:-1], 1))
        updates = d2.normalize_rows(d2.polar5(look), ema)
        offset = 0
        for p in params:
            if id(p) in owners:
                sample = [offset + i for i in ix]
                update = updates[sample]
                prev = p.detach()[ix]
                decay = torch.where(prev * update > 0, prev, 0.0)
                expect = prev.add(decay, alpha=-group["lr"] * group["weight_decay"])
                expect.add_(update, alpha=-group["lr"])
                predicted[owners[id(p)]] = ix, expect, ema[sample], torch.stack([buffers[i] for i in sample])
            offset += len(p)
    _require(set(predicted) == set(owners.values()), "missing shared bank sentinel")
    return predicted


def _verify_sentinels(model, opt, predicted):
    err = 0.0
    for (a, key), (ix, expect, ema, buf) in predicted.items():
        p = getattr(model.layers[a].experts, key)
        st = opt.muon.state[p]
        for got, want in ((p.detach()[ix], expect), (st["row_ema"][ix], ema),
                          (st["momentum_buffer"][ix], buf)):
            diff = float((got - want).abs().max())
            _require(math.isfinite(diff) and diff <= 2e-7, f"physical update mismatch {a}/{key}: {diff}")
            err = max(err, diff)
    return err


def audit_training(name, schedule, *, micro_b=6, steps=5):
    """Full 12 x 1024 logical updates on the real schedule, CPU FP32 only."""
    import time
    _require(not torch.cuda.is_initialized() and schedule.x.shape[1:] == (12, 1024), "CPU/full batch required")
    model = build_model(name).train()
    if not model.vanilla:
        model.configure_dispatch("exact")
    options = configure(model, fast.Options(rms=False, async_stats=True))
    opt = optimizer(model)
    update = make_step(model, opt, micro_b, 12 // micro_b, options)
    report = dict(optimizer=check_ownership(model, opt), micro_b=micro_b, accum=12 // micro_b,
                  steps=[], data="64 MiB real PackedSchedule prefix", schedule_sha256=schedule.sha256,
                  dispatch="dense" if model.vanilla else "exact", dtype="float32")
    calls = 0
    predicted = {}

    def before_muon(*_):
        nonlocal calls, predicted
        calls += 1
        row["gradients"] = _check_gradients(model)
        if name == F5 and calls == 1:
            predicted = _pool_sentinels(model, opt)

    hook = opt.muon.register_step_pre_hook(before_muon)
    totals = {}
    start = time.perf_counter()
    for i in range(steps):
        x, y = schedule.get(i, torch.device("cpu"))
        row = dict(step=i+1, valid=int((y >= 0).sum()))
        factor = arena.schedule_factor(i + 1, schedule.steps)
        loss, norm = update(x, y, factor, schedule.x[i])
        row.update(loss=float(loss), grad_norm_before_clip=float(norm), lr_factor=factor)
        _require(calls == i+1 and math.isfinite(float(loss)) and math.isfinite(float(norm)),
                 "unexpected optimizer calls or nonfinite step")
        if name == F5:
            counters = {}
            for a, b in PAIRS:
                site = model.layers[a].experts
                _require(site._pending is None, "half-committed pair")
                for key in ("up", "down"):
                    p = getattr(site, key)
                    st = opt.muon.state[p]
                    _require(st["row_ema"].shape == (*p.shape[:-1], 1), "row EMA shape")
                    counters[f"{a}/{b}.{key}"] = int(st["step"])
            _require(set(counters.values()) == {i+1}, "wrong physical step count")
            row["bank_steps"] = counters
            if predicted:
                report["first_update_check"] = dict(matrices=4 * len(predicted),
                    weight_momentum_ema_max_abs=_verify_sentinels(model, opt, predicted))
                predicted.clear()
        if name == T0:
            _require(int(opt.sinkhorn.state[model.emb.weight]["step"]) == i+1, "wrong vocabulary step")
            _require(all(int(opt.muon.state[p]["step"]) == i+1
                         for layer in model.layers for p in (layer.q.weight, layer.kv.weight)),
                     "wrong Q/K step")
            row["sinkhorn_steps"] = i+1
        if update.last_counts:
            row["layers"] = {}
            for key, counts in update.last_counts.items():
                _require(int(counts.sum()) == K * row["valid"], f"dropped assignments in {key}")
                stats = _load_summary(counts)
                _require(stats["dead"] == 0 and stats["top_two_share"] < 0.75,
                         f"unused expert or instant collapse in {key}")
                row["layers"][key] = stats
                totals[key] = totals.get(key, 0) + counts
            if name == F5:
                row["pairs"] = {f"{a}/{b}": _load_summary(update.last_counts[str(a)] + update.last_counts[str(b)])
                                for a, b in PAIRS}
        _nonzero_norms({"all": torch.stack([p.detach().norm() for p in model.parameters()])}, "model")
        report["steps"].append(row)
        print(f"CPU {name} {i+1}/{steps} loss={float(loss):.7f} norm={float(norm):.6f} "
              f"gradients={row['gradients']['nonzero_finite']} elapsed={time.perf_counter()-start:.1f}s", flush=True)
    hook.remove()
    report["muon_step_calls"] = calls
    report["cumulative_layers"] = {k: _load_summary(v) for k, v in totals.items()}
    if name == F5:
        report["cumulative_pairs"] = {f"{a}/{b}": _load_summary(totals[str(a)] + totals[str(b)]) for a, b in PAIRS}
    if totals:
        _require(not any(s["dead"] for s in report["cumulative_layers"].values()), "dead layer routes")
    for group in opt.state_dict().values():
        for state in group["state"].values():
            for value in state.values():
                if torch.is_tensor(value):
                    _require(math.isfinite(float(value.norm())), "nonfinite optimizer state")
    report["finite_optimizer_state"] = True
    return report



def _numel(module):
    return sum(p.numel() for p in module.parameters()) if module is not None else 0


def accounting(model):
    """Storage, active applications and analytical full-context matrix products, 2 FLOPs/MAC."""
    c = model.c
    d, t = c.d, c.context
    sites = getattr(model, "sites", ())
    routers = sum(_numel(model.layers[i].experts.router) for i in sites)
    physical = sum(p.numel() for n, p in model.named_parameters()
                   if n.endswith((".experts.up", ".experts.down")))
    expert = 2 * d * getattr(model, "routed_width", 0)
    active = len(sites) * K * expert
    stored = _numel(model)
    draft_params = _numel(model.mtp)
    main = stored - draft_params
    applications = main - physical + active
    min_unique = applications - (len(PAIRS) * K * expert if model.arena_name == F5 else 0)
    attention = 2 * d**2 + 2 * d * c.kv * c.head + 2 * t * d
    mac = c.layers * attention + d * c.vocab
    mac += sum(_numel(b.up) + _numel(b.down) for b in model.layers)
    mac += routers + active
    if not model.vanilla:
        mac += c.layers * (d * c.heads + 2 * model.streams * d * 4)
        mac += len(c.static_layers) * (d + 2 * c.mem + 2 * c.mem * d)
        h, k, n, v = c.sem_heads, c.sem_key, c.sem_side, c.sem_value
        mac += len(c.readers) * (2*h*k*d + 2*h*k*n + h*n*16 + h*v*d + d + h*v)
        mac += sum(2 * d * (1 + i // c.depth_stride) for i in range(1, c.layers))
        mac += 3*d*64 + 2*t*64 + d + 65
    draft = 2 * model.k * (2*d*d + attention + 3*d*c.ff + d*c.vocab)
    head = (model.k + 1) * 2 * d * c.vocab
    forward = 2 * mac + draft
    conv = int(model.canon) * 2 * c.layers * 2 * d * 4
    stats = dict(stored_params=stored, main_params=main, mtp_params=draft_params,
                 active_main_params=applications, unique_active_main_bounds=[min_unique, applications],
                 expert_params=physical, active_expert_applications=active,
                 physical_experts=physical // expert if expert else 0, router_params=routers,
                 matrix_flops_token=2 * mac, canon_mac2_token=conv, matrix_plus_canon=2 * mac + conv,
                 mtp_flops_token=draft, training_forward_matrix=forward,
                 reference_training_matrix=3 * forward + head,
                 direct_ce_training_matrix_no_padding=3 * forward,
                 muon_matrix_flops_update=(v9_optim if model.arena_name == VANILLA else d2).muon_flops(model),
                 main_kv_bf16_bytes=2 * c.layers * c.kv * c.head * t * 2,
                 pointer_kv_bf16_bytes=0 if model.vanilla else 2 * t * 64 * 2,
                 mtp_kv_bf16_bytes=model.k * 2 * c.kv * c.head * t * 2)
    if sites:
        height = 256 if model.arena_name == F5 else 512
        n = len(model.layers[sites[0]].experts.bias)
        assignments = K * 6 * t
        tiles = (assignments + (height - 1) * n) // height
        padding = len(sites) * 2 * expert * (tiles * height - assignments) // (6 * t)
        stats["fast_b6"] = dict(tile=height, tiles=tiles, rows_per_site=tiles * height,
                                useful_rows_per_site=assignments, extra_forward_matrix_token=padding,
                                padded_training_matrix_token=3 * (forward + padding))
    return stats


def audit_cost(model):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode

    stats = accounting(model)
    name = model.arena_name
    expected = {F0: (103823888, 56637968, 119826562), F5: (103873040, 56687120, 119924866),
                F6: (103823888, 56637968, 119826562), T0: (60310672, 56637968, 138413056)}
    _require(tuple(stats[k] for k in ("stored_params", "active_main_params", "matrix_flops_token"))
             == expected[name], f"unexpected layout {name}")
    model.cache_dtype = torch.bfloat16
    cache = model.make_cache()
    actual = [cache.kv.untyped_storage().nbytes(),
              cache.copy_kv.untyped_storage().nbytes() if cache.copy_kv is not None else 0,
              model.make_cache(draft=True).kv.untyped_storage().nbytes() if model.k else 0]
    _require(actual == [stats[k + "_kv_bf16_bytes"] for k in ("main", "pointer", "mtp")], "KV accounting")
    stats["measured_kv_bf16_bytes"] = sum(actual)
    model.cache_dtype = torch.float32
    if not model.vanilla:
        model.configure_dispatch("exact")
    t = model.c.context
    x = torch.arange(t)[None, :] % model.c.vocab
    x[:, ::217] = v9_core.BOS
    y = torch.arange(1, t + 1)[None, :] % model.c.vocab
    with sdpa_kernel(SDPBackend.MATH):
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model.eval()(x)
            inf = counter.get_total_flops()
        with FlopCounterMode(display=False) as counter:
            loss, _ = model.train().objective(x, y)
            fwd = counter.get_total_flops()
            loss.backward()
            total = counter.get_total_flops()
    model.zero_grad(set_to_none=True)
    for key, result in zip(("matrix_flops_token", "training_forward_matrix", "reference_training_matrix"),
                           (inf, fwd, total), strict=True):
        _require(result == stats[key] * t, f"{name}: {key} {result/t} != {stats[key]}")
    stats["flop_counter"] = dict(context=t, math_sdpa=True, inference=inf // t, forward=fwd // t, total=total // t)
    return stats



def _bytes(tensor):
    return tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()


def _state_digest(model):
    import hashlib
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode("ascii"))
        digest.update(_bytes(tensor))
    return digest.hexdigest()


@torch.no_grad()
def audit_leakage(model):
    """Check raw head logits, returned log probabilities and discrete choices including BOS."""
    _require(model.emb.weight.device.type == "cpu", "CPU leakage preflight")
    model.eval()
    if not model.vanilla:
        model.configure_dispatch("exact")
    g = torch.Generator(device="cpu").manual_seed(1234)
    x = torch.randint(model.c.vocab, (2, 64), generator=g)
    x[:, [0, 32]] = model.c.vocab
    future, previous = x.clone(), x.clone()
    future[:, 40:] = (future[:, 40:] + 103) % model.c.vocab
    previous[:, 1:32] = (previous[:, 1:32] + 117) % model.c.vocab

    def snapshot(ids):
        h, info = model.features(ids)
        fields = dict(raw_logits=model.head(h), log_probs=model(ids)[0], hidden=h)
        for key, rec in info.get("moe", {}).items():
            fields["ids_" + key] = rec["ids"]
            fields["weights_" + key] = rec["probs"]
            if "signed_weights" in rec:
                fields["signed_" + key] = rec["signed_weights"]
        for key, rec in info["semantic"].items():
            fields["slots_" + key] = rec["slots"]
        if model.vanilla:
            draft = model.drafts(h, ids, v9_core.masks(ids, None, None))[0]
            fields["draft_logits"] = model.head(draft)
        return fields

    orig = snapshot(x)
    report = dict(batch=2, length=64, bos_positions=[0, 32], future_cut=40, compared=list(orig))
    for label, changed, region in (("future", future, slice(0, 40)), ("cross_bos", previous, slice(32, 64))):
        other = snapshot(changed)
        errors = {k: float((orig[k][:, region] - other[k][:, region]).abs().max()) for k in orig}
        _require(all(v == 0 for v in errors.values()), f"{model.arena_name} {label}: {errors}")
        _require(not torch.equal(orig["raw_logits"], other["raw_logits"]), "ineffective perturbation")
        report[label + "_max_abs"] = max(errors.values())
    if not model.vanilla:
        model.configure_dispatch("tiled")
    return report


def audit_t0(model):
    import hashlib
    import importlib.util
    torch.manual_seed(SEED)
    ref = v9_models.Model("T0_VanillaTransformer")
    _require(type(model) is type(ref) and model.c == ref.c and model.k == ref.k == 1, "T0 structure")
    _require(model.c.mtp_weight == 0.30 and model.anchor == 0 and model.c.z_loss == 1.e-4, "T0 objective")
    _require(list(model.state_dict()) == list(ref.state_dict()), "T0 state keys")
    initial = _state_digest(model)
    _require(_state_digest(ref) == initial, "T0 state bytes")
    for p, q in zip(model.parameters(), ref.parameters(), strict=True):
        _require(p.shape == q.shape and p.dtype == q.dtype and np.array_equal(_bytes(p), _bytes(q)),
                 "T0 initial weights")
    x = torch.randint(0, model.c.vocab, (3, 37))
    x[:, 0] = model.c.vocab
    x[0, [1, 2, 17]] = x[1, 8] = model.c.vocab
    y = torch.randint_like(x, high=model.c.vocab)
    y[0, 19:] = -100
    y[2] = -100
    prepared = v9_core.masks(x, None, None)
    with torch.no_grad():
        def outputs(m):
            h, _ = m.eval().features(x)
            return dict(raw_logits=m.head(h), returned_log_probs=m(x)[0],
                        draft_logits=m.head(m.drafts(h, x, prepared)[0]))
        a, b = outputs(model), outputs(ref)
        errors = {key: float((a[key]-b[key]).abs().max()) for key in a}
        _require(all(np.array_equal(_bytes(a[k]), _bytes(b[k])) for k in a), "T0 logits bytes")
        logits_sha = hashlib.sha256(_bytes(a["raw_logits"])).hexdigest()
    model.train()
    ref.train()
    loss, _ = ref.objective(x, y)
    loss.backward()
    draft_y = v9_models.draft_targets(y, prepared[0], 1)
    n, nd = (y >= 0).sum(), (draft_y >= 0).sum()
    # Exercise the v9 signature adapter and restoration with the actual CPU
    # fallback. No HIP entry point is called.
    original_attention = v9_core.tile_attention
    with _dense_attention(x.numpy(), torch.device("cpu"), True):
        unsplit = dense_piece(model, x, y, prepared, draft_y, n, nd)
    _require(v9_core.tile_attention is original_attention, "leaked attention override")
    _require(torch.equal(loss, unsplit), "T0 native loss mismatch")
    del unsplit
    split = 0.0
    for i in range(len(x)):
        ix = slice(i, i+1)
        piece = dense_piece(model, x[ix], y[ix], tuple(z[ix] for z in prepared), draft_y[ix], n, nd)
        piece.backward()
        split += float(piece.detach())
    diffs = [(p.grad - q.grad).norm().item() for p, q in zip(model.parameters(), ref.parameters(), strict=True)]
    rel = math.sqrt(sum(d*d for d in diffs) / sum(float(p.grad.norm())**2 for p in ref.parameters()))
    _require(rel < 5.e-5 and abs(float(loss.detach()) - split) < 5.e-6, "T0 accumulation mismatch")
    # Compare against the actual D2 partition from the independent dense arena.
    spec = importlib.util.spec_from_file_location("dense_d2", ROOT / "kora_v2_frontier" / "v10_optim.py")
    dense_d2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dense_d2)
    ref.balanced = ref.normuon = ref.cwd = True
    adam, muon = dense_d2.partition(ref)
    for group in adam:
        group["params"] = [p for p in group["params"] if p is not ref.emb.weight]
    sink = [dict(group="tied_vocab", params=[ref.emb.weight], mult=1., lr=dense_d2.ADAM_PEAK,
                 weight_decay=0., gamma=dense_d2.SINK_GAMMA)]
    opt_ref = dense_d2.HybridOptimizer(adam, muon, torch.device("cpu"), sink)
    opt = optimizer(model)
    with torch.no_grad():
        for p, q in zip(model.parameters(), ref.parameters(), strict=True):
            p.grad.copy_(q.grad)
    for m, o in ((model, opt), (ref, opt_ref)):
        nn.utils.clip_grad_norm_(m.parameters(), 1.)
        o.step()
    delta = max(float((p.detach() - q.detach()).abs().max())
                for p, q in zip(model.parameters(), ref.parameters(), strict=True))
    _require(delta == 0, f"v11 vs dense D2 first step: {delta}")
    return dict(initial_state_sha256=initial, raw_logits_sha256=logits_sha,
                cpu_attention_adapter_restored=True,
                same_class=True, initial_weights_bit_exact=True, outputs_bit_exact=True,
                initial_weight_max_abs=0., step_zero_max_abs=errors, params=_numel(model),
                mtp_weight=model.c.mtp_weight, z_loss=model.c.z_loss, widths=[l.c.ff for l in model.layers],
                native_objective_max_abs=0., split_loss_abs=abs(float(loss.detach())-split),
                split_grad_relative_l2=rel, main_targets=int(n), draft_targets=int(nd),
                independent_d2_update_max_abs=delta, q_heads=96, k_heads=48, packed_v_blocks=12,
                sinkhorn=dict(tensor="emb.weight", gamma=d2.SINK_GAMMA, K=d2.BALANCE_K, tau=d2.BALANCE_TAU))



def audit_signed():
    """Differentiate the coefficient function, including a zero beside a nonzero winner."""
    dt = torch.float64
    zero = torch.zeros(1, 12, dtype=dt)
    bias = zero.clone()
    bias[:, :2] = 1
    r = zero.clone()
    r[0, 1] = 0.03
    def by_expert(z):
        # The first and second rank can swap. Differentiate in physical ID
        # coordinates, just as the weighted sum does when the order flips.
        ids, weights, _ = signed_selection(z, bias)
        return torch.zeros_like(z).scatter(-1, ids, weights)

    for case in (zero, r):
        _require(torch.autograd.gradcheck(by_expert,
                                         (case.clone().requires_grad_(),), eps=1.e-7, atol=1.e-6),
                 "signed crossing derivative")
    jac = torch.autograd.functional.jacobian(signed_coefficients, zero).reshape(12, 12)
    theoretical = torch.eye(12, dtype=dt) * (SIGNED_GAIN / (K * SIGNED_EPS))
    _require(torch.allclose(jac, theoretical), "incorrect origin Jacobian")
    jacobians = []
    for value in (-1.e-9, 0., 1.e-9):
        x = r.clone()
        x[0, 0] = value
        jacobians.append(torch.autograd.functional.jacobian(by_expert, x))
    jump = float((jacobians[0] - jacobians[2]).abs().max())
    _require(jump < 1.e-4, "inconsistent one-sided Jacobians")
    ids, weights, _ = signed_selection(zero.float(), zero.float())
    _require(ids.tolist() == [[0, 1]] and not weights.any(), "zero tie rule")
    g = torch.Generator(device="cpu").manual_seed(SEED)
    samples = torch.randn(100_000, 12, generator=g) * (math.sqrt(512) * .001)
    ids, w, _ = signed_selection(samples, zero[0].float())
    reversed_ids, neg, _ = signed_selection(-samples, zero[0].float())
    _require(torch.equal(ids, reversed_ids) and torch.equal(w, -neg), "antipodal sign symmetry")
    _require(float(w.abs().max()) <= SIGNED_GAIN / K, "signed bound")
    power = (K * w).square().sum(-1)
    raw_power = (K * samples.gather(1, ids).tanh()).square().sum(-1)
    return dict(gradcheck=True, all_zero_value=0., zero_coefficient_slope=float(jac[0, 0]),
                jacobian_max_change_at_plus_minus_1e_9=jump, tie_ids=[0, 1],
                odd_symmetry_max_abs=float((w+neg).abs().max()), smooth_for_fixed_support=True,
                hard_top2_globally_continuous=False, draws=len(samples), logit_std=math.sqrt(512)*.001,
                coefficient_variance=float(w.var(unbiased=False)), mean_effective_power=float(power.mean()),
                unscaled_tanh_with_k_power=float(raw_power.mean()), negative_share=float((w < 0).float().mean()))


def audit_pool(model):
    a, b = PAIRS[0]
    site, mirror = model.layers[a].experts, model.layers[b].experts
    model.train()
    model.configure_dispatch("exact")
    _require(len(list(model.named_parameters(remove_duplicate=False))) == len(list(model.parameters())),
             "duplicate registered parameters")
    _require(len([k for k in model.state_dict() if k.endswith((".experts.up", ".experts.down"))]) == 8,
             "duplicate checkpoint tensors")
    g = torch.Generator(device="cpu").manual_seed(4118)
    x = torch.randn(1, 96, 512, generator=g)
    _require(torch.equal(twist(twist(x), True), x) and torch.equal(twist(twist(x)), -x), "J identities")
    scores = []
    for e in (site, mirror):
        z, _ = e(x, torch.zeros_like(x))
        scores.append((z * torch.randn(z.shape, generator=g)).sum())
    params = (site.up, site.down)
    ga, gb = [torch.autograd.grad(score, params, retain_graph=True) for score in scores]
    together = torch.autograd.grad(sum(scores), params)
    diffs = [float((u + v - w).abs().max()) for u, v, w in zip(ga, gb, together, strict=True)]
    _require(max(diffs) == 0 and all(bool(t.any()) for t in (*ga, *gb)), "shared gradient sum")
    del ga, gb, together, scores

    empty = torch.zeros(24, dtype=torch.long)
    hot = empty.clone()
    hot[:2] = 1100
    rest = torch.full((24,), 100, dtype=torch.long)
    rest[:2] = 0
    # Mutate a disposable controller only, never the audited model.
    import copy
    regulator = copy.deepcopy(site)
    before = _state_digest(regulator)
    regulator.commit(empty)
    regulator._accept(1, empty)
    _require(_state_digest(regulator) == before, "empty counts committed")
    regulator.eval().commit(hot)
    _require(regulator._pending is None, "eval counts committed")
    regulator.train()._accept(1, rest)
    _require(_state_digest(regulator) == before, "premature commit")
    regulator.commit(hot)
    for _ in range(7):
        regulator.commit(hot)
        regulator._accept(1, rest)
    _require(float(regulator.bias[0]) < float(regulator.layer_bias[1, 0]) < 0, "missing local pressure")
    rescue = copy.deepcopy(site)
    low = torch.tensor([0, 200] + [100] * 22)
    peer = torch.tensor([200, 0] + [100] * 22)
    rescue.commit(low)
    rescue._accept(1, peer)
    _require(not rescue.pool_bias.any() and rescue.bias[0] > rescue.bias[1],
             "a perfectly balanced pair should rescue a starved local row")
    return dict(bank_tensors=8, registered_once=True, inverse_exact=True, square_is_negative_identity=True,
                local_rescue_delta=float(rescue.bias[0] - rescue.bias[1]),
                two_use_gradient_sum_max_abs=max(diffs), eval_and_empty_commits_noop=True,
                synthetic_two_vs_22=dict(steps=8, hot_site_bias=float(regulator.bias[0]),
                                        other_site_bias=float(regulator.layer_bias[1, 0]),
                                        pooled_hot_load_ratio=6.0))


def audit_dispatch(model, layer=2):
    """Full-size site VJPs for exact/tiled and a CPU BF16 compact routing check."""
    site = model.layers[layer].experts
    model.train()
    g = torch.Generator(device="cpu").manual_seed(811)
    x = torch.randn(1, 48, 512, generator=g, requires_grad=True)
    grad = torch.randn(x.shape, generator=g)
    fields = (x, site.router.weight, site.up, site.down)
    results = []
    for path in ("exact", "tiled"):
        site.path = path
        out, rec = site(x, torch.zeros_like(x))
        grads = torch.autograd.grad(out, fields, grad)
        results.append((rec["ids"], out.detach(), *grads))
    left, right = results
    _require(torch.equal(left[0], right[0]), "tiled ID mismatch")
    rel = [float((a - b).norm() / a.norm().clamp_min(1.e-10)) for a, b in zip(left[1:], right[1:], strict=True)]
    _require(max(rel) < 1.e-4, f"tiled VJP difference {rel}")
    del results, left, right, grads, out
    # No HIP module is loaded. fast.compact(native=False) has a pure tensor implementation.
    records = []
    for collapsed in (False, True):
        tokens = 48
        flat = torch.arange(tokens * K) % len(site.up)
        ids = flat.view(-1, K) if not collapsed else torch.tensor([[2, 7]]).expand(tokens, K).contiguous()
        with torch.no_grad():
            values, counts, overflow, work = fast.compact(x[0], ids, site.up, site.down, 16, native=False)
            ref, want, _, _ = moe.dispatch(x[0].bfloat16(), ids, site.up.bfloat16(),
                                           site.down.bfloat16(), "exact")
        error = float((values.float() - ref.float()).norm() / ref.float().norm().clamp_min(1.e-10))
        _require(torch.equal(counts, want) and not overflow and error < 0.01, "compact CPU check")
        records.append(dict(collapsed=collapsed, active_experts=int((counts > 0).sum()),
                            assignments=int(counts.sum()), rows=int(work), relative_l2=error))
    return dict(tiled_vs_exact_relative_l2=dict(zip(("output", "input", "router", "up", "down"), rel, strict=True)),
                compact_bf16_cpu=records, hip_executed=False)


@torch.no_grad()
def initial_load(model, x):
    model.eval()
    model.configure_dispatch("exact")
    _, info = model.features(x)
    stats = info["moe"]
    weights = torch.cat([v.get("signed_weights", v["probs"]).reshape(-1, K) for v in stats.values()])
    row = dict(tokens=x.numel(), mean_effective_power=float((K * weights).square().sum(-1).mean()),
               variance=float(weights.var(unbiased=False)), negative_share=float((weights < 0).float().mean()),
               routed_rms=float(torch.stack([v["routed_ms"].mean() for v in stats.values()]).mean().sqrt()))
    if model.arena_name == F5:
        union = torch.zeros_like(x)
        for a, b in PAIRS:
            left, right = stats[str(a)]["ids"], stats[str(b)]["ids"]
            repeated = (left[..., :, None] == right[..., None, :]).sum((-2, -1))
            union += 2 * K - repeated
        row.update(distinct_physical_experts_mean=float(union.float().mean()),
                   distinct_physical_experts_bounds=[int(union.min()), int(union.max())])
    # Decode locality proxy only. Group adjacent rows, ignoring the short tail.
    for width in (1, 6):
        groups = x.numel() // width
        masks = {}
        for i in model.sites:
            n = len(model.layers[i].experts.bias)
            ids = stats[str(i)]["ids"].reshape(-1, K)[:groups * width]
            masks[i] = F.one_hot(ids, n).view(groups, width*K, n).any(1)
        separate = sum(mask.sum(-1) for mask in masks.values())
        together = (sum((masks[a] | masks[b]).sum(-1) for a, b in PAIRS)
                    if model.arena_name == F5 else separate)
        row[f"groups_of_{width}"] = dict(groups=groups, separate_reads=float(separate.double().mean()),
                                         perfect_pair_reuse=float(together.double().mean()))
    return row
