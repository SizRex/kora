"""Local AMD RX 7900 XTX (ROCm Pass 3) Wave 10 Kora v2.6 Arena Runner.

Reuses the verified Pass 3 HIP kernels in kora_v2_local_lab/ read-only (zero edits
to Pass 2/3 files), runs strictly ONE GPU process at a time with Windows WDDM TDR
phase barriers (13.5 GiB cap), evaluates with clean PyTorch eval + 5,000-draw paired
document bootstrap + optional 6 real benchmarks with full per-item paired_correct
bitstrings & per-document BPB arrays.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
import types
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "0")
os.environ.setdefault("KORA_CACHE_ONLY", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_V25_DIR = _ROOT / "kora_v25"
_LAB_DIR = _ROOT / "kora_v27" / "rocm_pass3"
for _p in (str(_HERE), str(_V25_DIR), str(_LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import v11_core as core  # noqa: E402
import v11_data as data  # noqa: E402
import v11_eval  # noqa: E402
import v11_frontier as frontier  # noqa: E402
import v11_models  # noqa: E402
import v11_optim  # noqa: E402
import v25_arms  # noqa: E402
import v26_arms  # noqa: E402
import v26_optim  # noqa: E402

import rocm_fast as p2  # noqa: E402
import rocm_fast_pass3 as p3  # noqa: E402
import rocm_copy_pass3 as p3_copy  # noqa: E402
import rocm_optim_pass3 as p3_optim  # noqa: E402
import rocm_trunk_pass3 as p3_trunk  # noqa: E402
import rocm_kernels_pass3 as p3_hip  # noqa: E402
import attention_pass3 as p3_attn  # noqa: E402
import semantic_pass3 as p3_sem  # noqa: E402


# ---------------------------------------------------------------------------
# Pass 3 V2.6 Forward / Backward Adapters (Zero Edits to kora_v2_local_lab)
# ---------------------------------------------------------------------------

def pointer_pass3_v26(module, h, x, a, prev, rel, y, draw=None, *, tile=p3_copy.COPY_TILE):
    """Pass 3 HIP FlashDualCopyDoc extended with P2 (CopyBridge) and Q2 (CopyCtxReadout)."""
    batch, t = x.shape
    heads = module.heads
    q = module._rms_head(module.q(h).float().unflatten(-1, (2, 32)), module.qn_w)
    key = module._rms_head(module.k(h).float().unflatten(-1, (2, 32)), module.kn_w)
    v = module.v(h).unflatten(-1, (2, 32))
    base, r0, r1, s0 = module.head_ctrl(h).float().unbind(-1)
    rec = torch.stack((2.0 * r0.tanh(), 2.0 * r1.tanh()), 1)
    self_bias = torch.stack((2.0 * s0.tanh(), (2.0 * module.self_bias_1.tanh()).expand_as(s0)), 1)
    ctrl = torch.stack((rec, self_bias), -1)
    scale = module.log_scale.clamp(math.log(0.125), math.log(4.0)).exp() / math.sqrt(32.0)
    credit = torch.stack([w.credit for w in module.witness])
    k = torch.cat((torch.zeros_like(key[:, :1]), key[:, :-1]), 1)
    par = torch.stack([z.reshape(heads) for z in (scale, module.beta1, module.beta2, credit)], -1)
    meta = torch.stack((x, prev, a, rel, y), -1).int()
    operands = [z.transpose(1, 2).to(torch.bfloat16).contiguous() for z in (q, k, v)]
    ctx_h, peak, sharp, lift, mass = p3_copy._Copy.apply(*operands, meta, par, ctrl, tile)
    # ctx_h: [B, 2, T, 32] -> ctx: [B, T, 64]
    ctx = ctx_h.transpose(1, 2).reshape(batch, t, 64).to(h.dtype)

    u = module.u_cmp
    mix = (
        base
        + u[0] * (peak[:, 0] - peak[:, 1])
        + u[1] * (sharp[:, 0] - sharp[:, 1])
        + u[2] * (lift[:, 0] - lift[:, 1])
    )
    p = mix.sigmoid()
    r = 1.0 - p
    high = p * peak[:, 0] + r * peak[:, 1]
    mass = p * mass[:, 0] + r * mass[:, 1]
    gate = module.gate(torch.cat((h, ctx, high.unsqueeze(-1)), -1)).float().squeeze(-1)
    gate = (
        gate
        + p * (module.witness[0].trust * lift[:, 0])
        + r * (module.witness[1].trust * lift[:, 1])
        + module.w_sharp[0] * sharp[:, 0]
        + module.w_sharp[1] * sharp[:, 1]
    )
    present = rel > 0
    if module.training and module.dropout:
        draw = torch.rand(gate.shape, device=x.device) if draw is None else draw
        present = present & (draw >= getattr(module, "drop_buf", module.dropout))

    details = dict(lift=(p * lift[:, 0] + r * lift[:, 1]).detach(), pi0=p.detach())
    if getattr(module, "use_p2", False):
        ctx_masked = ctx.float() * present.to(torch.float32).unsqueeze(-1)
        details["h_delta"] = module.bridge(ctx_masked.to(h.dtype))
    elif getattr(module, "use_q2", False):
        c_parts = []
        for m in (0, 1):
            w_m = module.copy_out_ctrl[m].float()
            s_m = 0.5 * torch.tanh(w_m[0] + w_m[1] * (peak[:, m] / 8.0) + w_m[2] * sharp[:, m])
            c_parts.append(F.rms_norm(ctx_h[:, m].float(), (32,), eps=1e-5) * s_m.unsqueeze(-1))
        ctx_gated = torch.cat(c_parts, dim=-1) * present.to(torch.float32).unsqueeze(-1)
        details["h_delta"] = module.copy_out(ctx_gated.to(h.dtype))

    return dict(
        target_mass_tensor=mass,
        target_mass=mass.detach(),
        src=x,
        gate_logit=gate,
        pre_gate=gate,
        enabled=present,
        guard_weight=module.confidence,
        lam=torch.where(present, gate.sigmoid(), 0.0),
        **details,
    )


def _linear_ce_j5(hidden, weight, labels, ptr, anchor, z_loss_val: float, chunk: int = 1024):
    """Chunked exact BF16/FP32 Linear+CopyCE supporting J5 copy-detached base anchor (1 - 0.75 * sg(lam))."""
    from torch.utils.checkpoint import checkpoint

    h_flat = hidden.flatten(0, -2)
    y_flat = labels.reshape(-1)
    losses, peaks, penalties = [], [], []
    for lo in range(0, y_flat.numel(), chunk):
        hi = min(y_flat.numel(), lo + chunk)
        ce, pk, pen = checkpoint(
            v26_arms._v26_head_tile,
            h_flat[lo:hi],
            weight,
            y_flat[lo:hi],
            True,
            z_loss_val,
            use_reentrant=False,
            preserve_rng_state=False,
        )
        losses.append(ce)
        peaks.append(pk)
        penalties.append(pen)
    base = torch.cat(losses).view_as(labels)
    peak = torch.cat(peaks).view_as(labels)
    penalty = torch.cat(penalties).view_as(labels)
    core.apply_confidence(ptr, peak)
    mass = ptr["target_mass_tensor"]
    mix = core.mix_nll(base, mass, ptr["gate_logit"], ptr["enabled"]).masked_fill(labels < 0, 0.0)
    valid = labels >= 0
    n = valid.sum().clamp_min(1)
    main = (mix + penalty).sum() / n
    raw_anchor = base.sum() / n
    lam_sg = ptr["lam"].detach()
    anchor_eff = (base * ((1.0 - 0.75 * lam_sg) * valid)).sum() / n
    return main + anchor * anchor_eff, torch.stack((main, raw_anchor)).detach()


def bridge_body_v26(layer, x, rope, allowed, i, value0, route, rel, change, before, use_q5: bool):
    z, c1, carry = p3_trunk.entry(layer, 0, x, rel, change=change, before=before)
    if getattr(allowed, "bounds", None) is not None and not use_q5 and getattr(layer, "_gated_qkv", False):
        q, k, v, gate = p3_trunk.prepare_qkv(layer, z, rope, value0, route)
        if i == 0:
            value0 = v.view(*z.shape[:2], 4, 64).transpose(1, 2)
        a = p3_attn.Attention.apply(q, k, v, allowed.bounds, gate).view(*z.shape[:2], 8, 64)
    else:
        a, value0 = layer.attention(z, rope, allowed, None, i, value0, route)
        if use_q5:
            u = F.rms_norm(layer.chan_gate(z).float(), (32,), eps=1e-5)
            d_rope = u.unsqueeze(-2) * layer.chan_pol[:, 0, :].float()
            d_nope = u.unsqueeze(-2) * layer.chan_pol[:, 1, :].float()
            delta_g = torch.cat((d_rope[..., :16], d_nope[..., :16], d_rope[..., 16:], d_nope[..., 16:]), -1)
            gate = (layer.output_gate(z).float().unsqueeze(-1) + delta_g).sigmoid()
            a = a * gate.to(a.dtype)
        else:
            a = a * layer.output_gate(z).sigmoid().unsqueeze(-1)
    d = layer.out(a.flatten(2)).contiguous()
    z, c2, mid = p3_trunk.entry(layer, 1, carry, rel, c1, d)
    pre = layer.up(z)
    y = p3_trunk.Square.apply(pre) if pre.numel() % 8 == 0 else F.relu(pre).square()
    out, read, info = p2._exit_stage(layer, z, layer.down(y), mid, c2, boundary=True)
    return out, value0, info, read


def bridge_v26(model, ids, rel, allowed, draws, labels):
    v26 = model.v26_flags
    if "p1" in v26:
        c3, a, b = v26_arms.history_ids_3(ids, None)
        mem = model.memory(a, b, ids, None if draws is None else draws[0], c3=c3)
    else:
        a, b = core.history_ids(ids, None)
        mem = p3_copy.static_memory(model.memory, a, b, ids, None if draws is None else draws[0])

    rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
    x = model.emb(ids)
    info = dict(semantic={}, depth={}, moe={}, address_replays=0)
    value0 = bank = None
    x = frontier.seed_streams(x, model.streams).contiguous()
    before = frontier.read_streams(x)
    use_q4 = "q4" in v26
    use_q5 = "q5" in v26

    for i, block in enumerate(model.layers):
        h = before
        if i % model.c.depth_stride == 0:
            anchor = F.rms_norm(h.float(), (model.c.d,), eps=1e-5).unsqueeze(-2)
            bank = anchor if bank is None else torch.cat((bank, anchor), -2)
        route = None
        if i:
            route = model.depth[str(i)]
            if not use_q4:
                h, info["depth"][str(i)], bank = p3_trunk.Depth.apply(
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
        x, value0, details, before = bridge_body_v26(
            block, x, rope, allowed, i, value0, route, rel, h.contiguous(), before, use_q5
        )
        if details is not None:
            info["moe"][str(i)] = details

    x0, x1 = x.unbind(-2)
    if use_q4:
        cos_01 = (
            F.rms_norm(x0.float(), (model.c.d,), eps=1e-5) * F.rms_norm(x1.float(), (model.c.d,), eps=1e-5)
        ).mean(-1, keepdim=True)
        beta = (model.backout_beta.float() + 0.25 * torch.tanh(model.backout_beta_cos.float()) * cos_01).clamp(0.0, 1.0)
        h_fin = beta * x0.float() + (1.0 - beta) * x1.float()
        rms = h_fin.square().mean(-1, keepdim=True).add(1e-5).sqrt()
        c_taps = bank[..., 1:4, :].float()
        c_align = ((h_fin / rms).unsqueeze(-2) * c_taps).mean(-1)
        eff_lam = model.backout_lam.float() + torch.tanh(model.backout_gs.float()) * c_align
        h_lm = model.final((h_fin - rms * (eff_lam.unsqueeze(-1) * c_taps).sum(-2)).to(x0.dtype))
    else:
        h_lm = model.final(p3.backout(model, x, bank))

    if "p5" in v26:
        bp = model.ptr_backout_beta.view_as(model.ptr_backout_beta)
        u_ptr = bp * x0 + (1.0 - bp) * x1
        rms_p = u_ptr.float().square().mean(-1, keepdim=True).add(1e-5).sqrt()
        u_ptr = u_ptr - rms_p * (model.ptr_backout_mu.view(1, 1, 4, 1) * bank[..., 0:4, :]).sum(-2)
        h_ptr = model.final(u_ptr)
    else:
        h_ptr = h_lm

    draw = None if draws is None else draws[1]
    if "p4" in v26:
        # P4 uses PyTorch same_k/two_k predicates with HIP dual_witness + HIP linear_ce!
        _, ptr_allowed = core.masks(ids, None, None)
        ptr = model.pointer(h_ptr, ids, a, b, ptr_allowed, None, draw)
        mass_t = (ptr["alpha"] * (ptr["src"][:, None, :] == labels[:, :, None])).sum(-1)
        ptr["target_mass_tensor"] = mass_t
        ptr["target_mass"] = mass_t.detach()
        info["pointer"] = ptr
    else:
        info["pointer"] = pointer_pass3_v26(
            model.pointer, h_ptr, ids, a, b, rel, labels, draw, tile=p3_copy.COPY_TILE
        )
    if "h_delta" in info["pointer"]:
        h_lm = h_lm + info["pointer"]["h_delta"]
    return h_lm, info


def pass3_v26_objective(self, x, y, isolated=None, prepared=None, *, trial=False, draws=None):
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
        return self._v26_plain_objective(x, y, isolated, prepared, trial=trial, draws=draws)

    if x.size(1) % 64 == 0:
        bounds = p3_attn.spans(x)
        rel = (torch.arange(x.numel(), device=x.device) - bounds[:, 0]).view_as(x)
        allowed = p3.Packed(None, bounds)
    else:
        rel, allowed = core.masks(x, None, None)

    labels = y.masked_fill(y == core.BOS, -100)
    h, info = bridge_v26(self, x, rel, allowed, draws, labels)
    anchor = self.anchor_buf
    z_val = float(self.z_loss_buf.item()) if "j2" in self.v26_flags else self.c.z_loss
    if "j5" in self.v26_flags:
        loss, parts = _linear_ce_j5(h, self.emb.weight[: core.V], labels, info["pointer"], anchor, z_val)
    else:
        loss, parts = p3_copy.linear_ce(
            h, self.emb.weight[: core.V], labels, info["pointer"], anchor, z_val, p3_copy.CE_TILE
        )
    info.update(loss_parts=parts, draft_losses=loss.new_empty(0))
    return loss, info


@torch.no_grad()
def v26_sinkhorn_step_gpu(opt_sink, use_j4: bool):
    """Run Pass 3 HIP Sinkhorn on tied_vocab (and on static_engram unless J4 subtable sparse is active)."""
    if not use_j4:
        p3_optim.balanced_step(opt_sink)
        return
    for group in opt_sink.param_groups:
        beta = float(group["momentum"])
        gamma = float(group["gamma"])
        rate = float(group["lr"] * gamma)
        sparse = bool(group.get("subtable_sparse", False))
        wd = float(group["weight_decay"])
        beta_lazy = float(group.get("beta_lazy", 0.99))
        n_sub = int(group.get("n_sub", 4))
        for p in group["params"]:
            if p.grad is None:
                continue
            state = opt_sink.state[p]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                state["step"] = 0
            if sparse:
                v26_optim._subtable_sparse_sinkhorn_step(
                    p.data,
                    p.grad,
                    state["momentum_buffer"],
                    rate,
                    beta=beta,
                    beta_lazy=beta_lazy,
                    wd=wd,
                    n_sub=n_sub,
                )
            else:
                p3_optim.balanced_matrix(p, p.grad, state["momentum_buffer"], beta, rate)
            state["step"] += 1


class V26Pass3Runner:
    """Self-contained Pass 3 ROCm training context with clean restore for PyTorch evaluation."""

    def __init__(self, model, opt, micro_b: int = 6, accum: int = 2):
        self.model = model
        self.opt = opt
        self.micro_b = micro_b
        self.accum = accum
        self.v26 = model.v26_flags
        self.options = p2.fast_options(micro_b)
        self.moe = sys.modules["v11_moe"]
        self.adam_peak = v11_optim.ADAM_PEAK
        self.zclip = v26_optim.ZClipFilter(warmup=50) if "j5" in self.v26 else None
        self.last_counts = {}
        self._saved_methods = {}

        p3_hip.module()
        # Configure Pass 2 base hooks without overwriting OctaSemReader (q1) or GramSchmidtDepthRoute (q4)
        saved_sem = None
        if "q1" in self.v26:
            saved_sem = model.semantic
            model.semantic = torch.nn.ModuleDict()
        p2_opts = dataclasses.replace(
            self.options,
            witness=False,
            bag=("q1" not in self.v26),
            depth=("q4" not in self.v26),
            interlayer=False,
        )
        try:
            p2.configure(model, p2_opts)
        finally:
            if saved_sem is not None:
                model.semantic = saved_sem

        # Keep pure v2.6 model.features & layer.forward for clean eval/probes (Pass 3 training uses bridge_v26 directly)
        for layer in model.layers:
            if hasattr(layer, "_plain_forward"):
                layer.forward = layer._plain_forward

        for w in model.pointer.witness:
            self._saved_methods[("w", id(w))] = (w, "forward", w.forward)
            w.forward = types.MethodType(p3.dual_witness, w)

        if "q1" not in self.v26:
            for r in model.semantic.values():
                self._saved_methods[("sem_s", id(r))] = (r, "scores", r.scores)
                self._saved_methods[("sem_f", id(r))] = (r, "forward", r.forward)
                r.scores = types.MethodType(p3_sem.scores, r)
                r.forward = types.MethodType(p3_sem.forward, r)

        for layer in model.layers:
            self._saved_methods[("attn", id(layer))] = (layer, "attention", layer.attention)
            layer.attention = types.MethodType(p3.packed_qkv, layer)
            layer._gated_qkv = "q5" not in self.v26

        model._v26_plain_objective = model.objective
        model.objective = types.MethodType(pass3_v26_objective, model)
        self.muon = p3_optim.MuonPlan(opt.muon)

    def restore_for_eval(self):
        """Restore pure PyTorch forward paths for exact bit-clean evaluation."""
        for obj, attr, orig in self._saved_methods.values():
            setattr(obj, attr, orig)
        self.model.objective = self.model._v26_plain_objective
        # Also restore p2.configure patched methods to clean PyTorch eval
        for layer in self.model.layers:
            if hasattr(layer, "_plain_forward"):
                layer.forward = layer._plain_forward
            if hasattr(layer, "_plain_attention"):
                layer.attention = layer._plain_attention
        if hasattr(self.model, "_plain_features"):
            self.model.features = self.model._plain_features

    @contextlib.contextmanager
    def execute(self):
        from v11_semantic import Semantic

        with contextlib.ExitStack() as stack:
            stack.enter_context(p2.execution(self.model, self.options))
            if "q1" not in self.v26:
                stack.enter_context(patch.object(Semantic, "select", p3_sem.selector(Semantic.select)))
            stack.enter_context(patch.object(self.moe, "dispatch", p3.eval_dispatch(self.moe.dispatch, self.model)))
            stack.enter_context(patch.object(self.moe, "selection", p3_trunk.router(self.moe.selection, self.model)))
            stack.enter_context(patch.object(p2, "_Grouped", p3_trunk.SquaredExperts))
            stack.enter_context(patch.object(p2, "packed_attention", p3.packed_attention))
            yield

    def step(self, x, y, host_ids, step_1based: int, total_steps: int) -> tuple[float, float]:
        model, opt, v26 = self.model, self.opt, self.v26
        lr_factor = v26_optim.schedule_factor_v26(step_1based, total_steps, v26)
        v26_optim.apply_v26_cooldown(model, opt, step_1based / total_steps, lr_factor)
        toks_per_step = x.numel()
        for group in opt.param_groups:
            mult = v26_optim.group_mult_v26(group, step_1based, total_steps, toks_per_step, v26)
            group["lr"] = lr_factor * self.adam_peak * mult

        opt.zero_grad(set_to_none=True)
        valid = (y >= 0) & (y != core.BOS)
        denom = valid.sum().clamp_min(1)
        tok_scale = (denom.float() / float(toks_per_step)).clamp_max(1.0) if "j5" in v26 else 1.0

        token = p2._update_casts.set({} if self.accum > 1 else None)
        counts, slots = {}, {}
        total_loss = 0.0
        try:
            for a_idx in range(self.accum):
                sl = slice(a_idx * self.micro_b, (a_idx + 1) * self.micro_b)
                keep = valid[sl]
                w_num = keep.sum()
                weight = w_num.double() / denom
                grad_weight = (weight.float() * tok_scale) if "j5" in v26 else weight.float()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, info = model.objective(x[sl], y[sl])
                torch.cuda.synchronize()
                (loss * grad_weight).backward()
                torch.cuda.synchronize()
                total_loss = total_loss + loss.detach().double() * weight
                with torch.no_grad():
                    for key, rec in info["moe"].items():
                        row = self.moe.histogram(rec["ids"], 12, keep)
                        counts[key] = row if key not in counts else counts[key] + row
                    for key, rec in info["semantic"].items():
                        slots.setdefault(key, []).append(rec["slots"].detach())
                del info
        finally:
            casts = p2._update_casts.get()
            if casts is not None:
                casts.clear()
            p2._update_casts.reset(token)

        if self.zclip is not None:
            gnorm_t, _ = self.zclip.clip(model.parameters())
        else:
            gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.cuda.synchronize()

        self.muon.step()
        torch.cuda.synchronize()
        if opt.sinkhorn is not None:
            v26_sinkhorn_step_gpu(opt.sinkhorn, "j4" in v26)
        torch.cuda.synchronize()
        opt.adamw.step()
        torch.cuda.synchronize()

        with torch.no_grad():
            for key, count in counts.items():
                model.layers[int(key)].experts.commit(count)
            full = {k: torch.cat(parts, dim=0) for k, parts in slots.items()}
            core.commit_readers(model.semantic, full, valid, True)
        torch.cuda.synchronize()
        self.last_counts = counts
        return float(total_loss.item()), float(gnorm_t.item())


# ---------------------------------------------------------------------------
# Data Loading, Probe, Enhanced Benchmarks & Paired Bootstrap
# ---------------------------------------------------------------------------

def load_arena_data(mib: int, seed: int):
    directory, digest = data.generation_paths(_ROOT / "local_cache_v7", 256)
    tok, streams, val, bench, _meta = data.read_generation(directory, digest, 256)
    lengths = np.array(list(map(len, data.byte_table(tok))), dtype=np.int64)
    if mib < 256:
        for domain, docs in streams.items():
            n, goal = 0, (mib << 20) * data.MIX[domain] // 100
            for i, doc in enumerate(docs):
                n += int(lengths[doc].sum())
                if n >= goal:
                    streams[domain] = docs[: i + 1]
                    break
    rare, _ = data.rare_set(streams)
    sched = data.PackedSchedule(streams, batch=12, context=1024, seed=seed)
    return dict(
        cache_dir=directory,
        cache_digest=digest,
        tok=tok,
        lengths=lengths,
        val=val,
        rare=rare,
        bench=bench,
        sched=sched,
    )


def eval_probe(model, probe_obj, dev) -> dict:
    return probe_obj(model)


@torch.inference_mode()
def benchmark_with_items(model, key: str, items, dev, bs: int = 16) -> dict:
    """Exact v11_eval.benchmark plus paired_correct bitstrings on PIQA and LAMBADA too."""
    model.eval()
    chunks = []
    scores = [np.zeros(len(tgt)) for _, tgt, _, _ in items]
    exact = np.ones(len(items), bool)
    xray = key in ("arc", "hella", "piqa")
    base_scores = [np.zeros_like(s) for s in scores] if xray else None
    c = model.c.context
    for i, (prompt, tgt, _, _) in enumerate(items):
        for j, ids in enumerate(tgt):
            for off in range(0, len(ids), c // 2):
                part = ids[off : off + c // 2]
                left = (prompt + ids[:off])[-(c + 1 - len(part)) :]
                chunks.append((left + part[:-1], part, i, j))
    chunks.sort(key=lambda r: len(r[0]))
    for lo in range(0, len(chunks), bs):
        group = chunks[lo : lo + bs]
        x = np.full((len(group), len(group[-1][0])), core.V, np.int64)
        y = np.full_like(x, -100)
        for b, (seq, part, _, _) in enumerate(group):
            x[b, : len(seq)] = seq
            y[b, len(seq) - len(part) : len(seq)] = part
        y_t = torch.as_tensor(y, device=dev)
        with v11_eval.amp(dev):
            h, info = model.features(torch.as_tensor(x, device=dev), isolated=core._SINGLE)
            loss, greedy, base_loss = v11_eval.continuation_scores(
                model, h, info, y_t, key == "lambada", with_base=True
            )
        nll = loss.cpu().numpy()
        if xray:
            base_loss_np = base_loss.cpu().numpy()
        if greedy is not None:
            greedy_np = greedy.cpu().numpy()
        off = 0
        for _, part, i, j in group:
            end = off + len(part)
            scores[i][j] += nll[off:end].sum(dtype=np.float64)
            if xray:
                base_scores[i][j] += base_loss_np[off:end].sum(dtype=np.float64)
            if greedy is not None:
                exact[i] &= greedy_np[off:end].all()
            off = end
        del h, info, loss
    if key == "lambada":
        return dict(
            n=len(items),
            exact=float(exact.mean()),
            paired_correct=dict(exact="".join("1" if v else "0" for v in exact.tolist())),
        )
    if key in ("human", "mbpp"):
        nb = sum(len(r[2][0].encode()) for r in items)
        return dict(n=len(items), bytes=nb, bpb=float(sum(s[0] for s in scores) / math.log(2) / nb))

    def grade(values):
        correct, norm_correct = [], []
        for s, (_, _, opts, label) in zip(values, items, strict=True):
            correct.append(int(s.argmin() == label))
            norm_correct.append(int((s / [max(1, len(o) - 1) for o in opts]).argmin() == label))
        return dict(acc=float(np.mean(correct)), acc_norm=float(np.mean(norm_correct))), (correct, norm_correct)

    mix, correct = grade(scores)
    base, bcorrect = grade(base_scores)
    res = dict(n=len(items), **mix, mix=mix, base_only=base, paired_correct={})
    for metric, live, plain in zip(("acc", "acc_norm"), correct, bcorrect, strict=True):
        res["paired_correct"][metric] = dict(mix="".join(map(str, live)), base_only="".join(map(str, plain)))
    return res


def paired_bootstrap_vs_base(base_nat: dict, arm_nat: dict, draws: int = 5000) -> dict:
    rng = np.random.default_rng(data.SEED)
    per_dom = {}
    for k in (*data.MIX, "wiki"):
        mb = np.asarray(base_nat["domains"][k]["by_document"], np.float64)
        ma = np.asarray(arm_nat["domains"][k]["by_document"], np.float64)
        assert mb.shape == ma.shape and np.all(mb[:, 1::2] == ma[:, 1::2])
        n_docs = mb.shape[0]
        sb, sa = [], []
        for j in range(0, draws, 250):
            ids = rng.integers(n_docs, size=(min(250, draws - j), n_docs))
            sb.append(mb[ids].sum(1))
            sa.append(ma[ids].sum(1))
        sb = np.concatenate(sb, axis=0)
        sa = np.concatenate(sa, axis=0)
        raw_b, raw_a = mb.sum(0), ma.sum(0)
        per_dom[k] = {}
        for col, mkey in ((0, "bpb"), (2, "rare_bpb")):
            if raw_b[col + 1] == 0:
                continue
            ok = sb[:, col + 1] > 0
            tb = sb[ok, col] / sb[ok, col + 1]
            ta = sa[ok, col] / sa[ok, col + 1]
            diff = ta - tb
            per_dom[k][mkey] = (
                float(raw_a[col] / raw_a[col + 1] - raw_b[col] / raw_b[col + 1]),
                diff,
            )
    out = {}
    for k in (*data.MIX, "wiki"):
        out[k] = {}
        for mkey, (delta, diff) in per_dom[k].items():
            out[k][mkey] = dict(
                delta=delta,
                ci95=np.quantile(diff, [0.025, 0.975]).tolist(),
                p_better=float((diff < 0.0).mean()),
            )
    # Weighted Mix (45/30/25)
    for mkey in ("bpb", "rare_bpb"):
        if all(mkey in per_dom[k] for k in data.MIX):
            delta = sum(per_dom[k][mkey][0] * w / 100.0 for k, w in data.MIX.items())
            diff = sum(per_dom[k][mkey][1] * w / 100.0 for k, w in data.MIX.items())
            out[f"mix_{mkey}"] = dict(
                delta=float(delta),
                ci95=np.quantile(diff, [0.025, 0.975]).tolist(),
                p_better=float((diff < 0.0).mean()),
            )
    return out


# ---------------------------------------------------------------------------
# Train & Evaluate One Arm
# ---------------------------------------------------------------------------

def run_one_arm(
    arm_token: str,
    bundle: dict,
    *,
    seed: int,
    max_steps: int | None,
    do_benchmarks: bool,
    save_ckpt: Path | None,
    log_every: int = 200,
) -> dict:
    dev = torch.device("cuda")
    canon, v26 = v26_arms.resolve_v26_arm(arm_token)
    tok_path = bundle["cache_dir"] / "tokenizer.json"
    model = v26_arms.build_v26_model(arm_token, seed=seed, tokenizer_path=tok_path).train().to(dev)
    opt = v26_optim.build_v26_optimizer(model, dev)
    runner = V26Pass3Runner(model, opt, micro_b=6, accum=2)

    sched = bundle["sched"]
    total_steps = sched.steps
    limit = total_steps if max_steps is None else min(total_steps, max_steps)
    swa = v26_optim.GatedCPUSWA(total_steps) if "j3" in v26 else None
    probe_obj = v11_eval.ValidationProbe(bundle["val"], bundle["lengths"], dev)
    eval_at = {round(i * limit / 10) for i in range(11)} if limit >= 100 else {0, limit}
    probe_curve = []

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    print(f"\n=== [{canon}] flags={sorted(v26)} seed={seed} steps={limit}/{total_steps} ===", flush=True)

    # Probe step 0 on clean eval
    def run_probe_clean(step_i: int, tag: str = ""):
        # Use clean model features during inference (eval() bypasses pass3_v26_objective & dual_witness)
        from v11_semantic import Semantic

        was_sem = {}
        if "q1" not in v26:
            for k, r in model.semantic.items():
                was_sem[k] = (r.scores, r.forward)
                r.scores = types.MethodType(Semantic.scores, r)
                r.forward = types.MethodType(Semantic.forward, r)
        was_attn = {}
        for idx_l, layer in enumerate(model.layers):
            was_attn[idx_l] = layer.attention
            if hasattr(layer, "_plain_attention"):
                layer.attention = layer._plain_attention
        try:
            res = eval_probe(model, probe_obj, dev)
        finally:
            for k, (sc_fn, fw_fn) in was_sem.items():
                model.semantic[k].scores = sc_fn
                model.semantic[k].forward = fw_fn
            for idx_l, a_fn in was_attn.items():
                model.layers[idx_l].attention = a_fn
        rec = dict(step=step_i, tag=tag, **res)
        return rec

    if 0 in eval_at and limit >= 100:
        p0 = run_probe_clean(0, "init")
        probe_curve.append(p0)

    t_train_start = time.perf_counter()
    warm_steps = min(20, max(2, limit // 5))
    steady_s = 0.0
    steady_toks = 0
    total_toks = 0
    min_exp_count = 10**9
    max_step_ms = 0.0
    last_loss = last_gnorm = 0.0
    step_ms_list = []

    with runner.execute():
        for j in range(limit):
            st = time.perf_counter()
            x, y = sched.get(j, "cuda")
            loss_v, gnorm_v = runner.step(x, y, sched.x[j], j + 1, total_steps)
            dt = time.perf_counter() - st
            dt_ms = dt * 1000.0
            if not (math.isfinite(loss_v) and math.isfinite(gnorm_v) and gnorm_v > 0.0):
                raise FloatingPointError(f"{canon} step {j + 1}: nonfinite loss={loss_v} gnorm={gnorm_v}")
            counts = torch.stack(list(runner.last_counts.values())).cpu()
            exp_valid = int(sched.valid[j])
            if counts.shape != (8, 12) or not bool((counts.sum(-1) == 2 * exp_valid).all()):
                raise RuntimeError(f"{canon} step {j + 1}: lost expert assignment!")
            min_exp_count = min(min_exp_count, int(counts.min().item()))
            last_loss, last_gnorm = loss_v, gnorm_v
            total_toks += exp_valid
            if j >= warm_steps:
                steady_s += dt
                steady_toks += exp_valid
                max_step_ms = max(max_step_ms, dt_ms)
                step_ms_list.append(dt_ms)

            if swa is not None:
                swa.maybe_record(model, j + 1)

            if (j + 1) in eval_at and limit >= 100:
                pr = run_probe_clean(j + 1, "mid" if j + 1 < limit else "final_raw")
                probe_curve.append(pr)
                doms = pr["domains"]
                print(
                    f"  [probe {j+1}/{limit}] mix={pr['mix_bpb']:.5f} en={doms['en']:.5f} "
                    f"cosmo={doms['cosmo']:.5f} code={doms['code']:.5f} wiki={doms['wiki']:.5f}",
                    flush=True,
                )
            elif (j + 1) % log_every == 0 or j + 1 == limit or j == 0:
                cur_tps = (steady_toks / steady_s) if steady_s > 0 else (exp_valid / max(dt, 1e-6))
                print(
                    f"  step {j+1}/{limit} loss={loss_v:.5f} gnorm={gnorm_v:.4f} "
                    f"ms={dt_ms:.1f} steady_tps={cur_tps:,.0f}",
                    flush=True,
                )

    train_s = time.perf_counter() - t_train_start
    peak_alloc = torch.cuda.max_memory_allocated() / p3.GIB
    peak_res = torch.cuda.max_memory_reserved() / p3.GIB
    steady_tps = steady_toks / max(steady_s, 1e-9)
    med_ms = float(np.median(step_ms_list)) if step_ms_list else 0.0

    # Restore pure PyTorch model methods for exact clean evaluation & optional SWA gate
    runner.restore_for_eval()
    model.eval()

    swa_report = None
    if swa is not None and limit == total_steps:
        raw_p = probe_curve[-1]["mix_bpb"] if probe_curve else eval_probe(model, probe_obj, dev)["mix_bpb"]
        swa_report = swa.evaluate_and_gate(model, raw_p, lambda: eval_probe(model, probe_obj, dev)["mix_bpb"])
        print(
            f"  [J3 SWA gate] accepted={swa_report['accepted']} raw={swa_report['raw_bpb']:.5f} "
            f"swa={swa_report['swa_bpb']:.5f} snaps={swa_report['snapshots']}",
            flush=True,
        )

    diag = v26_arms.v26_diagnostics(model)
    if runner.zclip is not None:
        diag["j5_zclip"] = dict(clips=runner.zclip.clips, outliers=runner.zclip.outliers, mu=round(runner.zclip.mu, 5))

    # Full natural validation + B3 Bayesian guard (skipped on tiny smoke runs < 50 steps)
    nat = None
    benches = None
    if limit >= 50:
        t_ev = time.perf_counter()
        overwrite = v11_eval.overwrite_docs(bundle["tok"])
        nat = v11_eval.natural(model, bundle["val"], bundle["rare"], bundle["lengths"], dev, bs=8, guard=True, overwrite=overwrite)
        ev_s = time.perf_counter() - t_ev
        print(
            f"  [NATURAL {canon}] Mix={nat['weighted_bpb']:.5f} en={nat['domains']['en']['bpb']:.5f} "
            f"cosmo={nat['domains']['cosmo']['bpb']:.5f} code={nat['domains']['code']['bpb']:.5f} "
            f"wiki={nat['domains']['wiki']['bpb']:.5f} rare={nat['rare_bpb']:.5f} ({ev_s:.1f}s)",
            flush=True,
        )
        if do_benchmarks:
            t_b = time.perf_counter()
            tasks = v11_eval.build_tasks(bundle["tok"], bundle["bench"])
            benches = {}
            for bkey in ("arc", "hella", "piqa", "lambada", "human", "mbpp"):
                benches[bkey] = benchmark_with_items(model, bkey, tasks[bkey], dev, bs=16)
            print(
                f"  [BENCH {canon}] ARC={benches['arc']['acc']:.4f}/{benches['arc']['acc_norm']:.4f} "
                f"Hella={benches['hella']['acc']:.4f}/{benches['hella']['acc_norm']:.4f} "
                f"PIQA={benches['piqa']['acc']:.4f}/{benches['piqa']['acc_norm']:.4f} "
                f"LAMBADA={benches['lambada']['exact']:.4f} HE={benches['human']['bpb']:.4f} "
                f"MBPP={benches['mbpp']['bpb']:.4f} ({time.perf_counter()-t_b:.1f}s)",
                flush=True,
            )

    if save_ckpt is not None:
        save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(arm=canon, flags=sorted(v26), seed=seed, state_dict=model.state_dict()), save_ckpt)

    # MoE bias summary across all 8 MoE layers
    moe_bias_ranges = {
        str(i): [
            round(float(model.layers[i].experts.bias.min().item()), 4),
            round(float(model.layers[i].experts.bias.max().item()), 4),
        ]
        for i in model.sites
    }

    result = dict(
        arm=canon,
        token=arm_token,
        flags=sorted(v26),
        seed=seed,
        steps=limit,
        total_steps=total_steps,
        tokens=total_toks,
        train_seconds=round(train_s, 2),
        steady_tok_s=round(steady_tps, 2),
        median_step_ms=round(med_ms, 2),
        max_step_ms=round(max_step_ms, 2),
        peak_alloc_gib=round(peak_alloc, 3),
        peak_reserved_gib=round(peak_res, 3),
        last_loss=round(last_loss, 6),
        last_gnorm=round(last_gnorm, 5),
        min_expert_count=min_exp_count,
        moe_bias_ranges=moe_bias_ranges,
        probe_curve=probe_curve,
        swa=swa_report,
        diagnostics=diag,
        natural=nat,
        benchmarks=benches,
    )

    del runner, opt, model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description="Kora v2.6 Local RX 7900 XTX ROCm Pass 3 Arena")
    parser.add_argument("--mib", type=int, choices=(64, 256), default=64)
    parser.add_argument("--seed", type=int, default=v26_arms.SEED)
    parser.add_argument("--steps", type=int, default=None, help="Cap steps (e.g. 6 for GPU smoke test)")
    parser.add_argument("--arms", nargs="+", required=True, help="List of Kora v2.6 arms or CUSTOM:... specs")
    parser.add_argument("--benchmarks", action="store_true", help="Run all 6 real downstream benchmarks")
    parser.add_argument("--save-ckpts", action="store_true", help="Save .pt checkpoints for each arm")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for results.json")
    parser.add_argument("--log-every", type=int, default=200)
    args = parser.parse_args()

    dev_info = p3.prepare_device(cap=13.5)
    p3_hip.qualified_path()
    bundle = load_arena_data(args.mib, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    res_path = args.out / "results.json"

    if res_path.exists():
        archive = json.loads(res_path.read_text(encoding="utf-8"))
    else:
        archive = dict(
            device=dev_info,
            mib=args.mib,
            seed=args.seed,
            schedule_sha=bundle["sched"].sha256,
            cache_digest=bundle["cache_digest"],
            steps_total=bundle["sched"].steps,
            tokens_total=bundle["sched"].tokens,
            arms={},
            bootstrap_vs_base={},
        )

    for arm_tok in args.arms:
        canon, _ = v26_arms.resolve_v26_arm(arm_tok)
        key = canon if args.seed == v26_arms.SEED else f"{canon}_s{args.seed}"
        if key in archive["arms"] and args.steps is None:
            print(f"SKIP already completed: {key}", flush=True)
            continue
        ckpt_p = (args.out / f"{key}.pt") if args.save_ckpts else None
        rec = run_one_arm(
            arm_tok,
            bundle,
            seed=args.seed,
            max_steps=args.steps,
            do_benchmarks=args.benchmarks,
            save_ckpt=ckpt_p,
            log_every=args.log_every,
        )
        archive["arms"][key] = rec
        # Recompute paired bootstrap vs V25_Base whenever available
        base_key = "V25_Base" if "V25_Base" in archive["arms"] else (
            f"V25_Base_s{args.seed}" if f"V25_Base_s{args.seed}" in archive["arms"] else None
        )
        if base_key and archive["arms"][base_key].get("natural") is not None:
            base_nat = archive["arms"][base_key]["natural"]
            for ak, arec in archive["arms"].items():
                if ak != base_key and arec.get("natural") is not None:
                    archive["bootstrap_vs_base"][ak] = paired_bootstrap_vs_base(base_nat, arec["natural"])
        tmp = res_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(archive, indent=2), encoding="utf-8")
        tmp.replace(res_path)

    # Final concise summary table
    print("\n================ WAVE 10 KORA V2.6 SUMMARY ================", flush=True)
    base_key = "V25_Base" if "V25_Base" in archive["arms"] else None
    base_mix = archive["arms"][base_key]["natural"]["weighted_bpb"] if (base_key and archive["arms"][base_key].get("natural")) else None
    for ak, r in archive["arms"].items():
        if r.get("natural"):
            mix = r["natural"]["weighted_bpb"]
            dm = (mix - base_mix) if base_mix is not None else 0.0
            pb = archive["bootstrap_vs_base"].get(ak, {}).get("mix_bpb", {}).get("p_better")
            pb_s = f" p={pb:.3f}" if pb is not None else ""
            print(
                f"{ak:26s} Mix={mix:.5f} ({dm:+.5f}{pb_s}) "
                f"en={r['natural']['domains']['en']['bpb']:.5f} "
                f"cos={r['natural']['domains']['cosmo']['bpb']:.5f} "
                f"code={r['natural']['domains']['code']['bpb']:.5f} "
                f"wiki={r['natural']['domains']['wiki']['bpb']:.5f} "
                f"rare={r['natural']['rare_bpb']:.5f} "
                f"tps={r['steady_tok_s']:,.0f} vram={r['peak_reserved_gib']:.2f}G",
                flush=True,
            )
        else:
            print(
                f"{ak:26s} SMOKE loss={r['last_loss']:.5f} gnorm={r['last_gnorm']:.4f} "
                f"tps={r['steady_tok_s']:,.0f} med_ms={r['median_step_ms']:.1f} vram={r['peak_reserved_gib']:.2f}G",
                flush=True,
            )


if __name__ == "__main__":
    rc = 1
    try:
        main()
        rc = 0
    except SystemExit as exc:
        rc = int(exc.code or 0)
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
