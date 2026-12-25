"""Local AMD RX 7900 XTX (ROCm Pass 3) Wave 11 Kora v2.7 Arena Runner.

Supports all Neon (Z1-Z5) and Opus 5.5 (W1-W5) Wave 11 breakthroughs plus any
v2.6/v2.7 CUSTOM combination while reusing kora_v2_local_lab/ Pass 3 HIP kernels
100% read-only (zero edits to Pass 2/3 files). Includes WDDM TDR phase barriers,
13.5 GiB cap, V27MuonPlan (arbitrary ld % 32 == 0), Opus erosion-test telemetry,
5,000-draw paired document bootstrap, and full 6 real downstream benchmarks with
per-item paired_correct bitstrings.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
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
_V26_DIR = _ROOT / "kora_v27"
_LAB_DIR = _ROOT / "kora_v27" / "rocm_pass3"
for _p in (str(_HERE), str(_V26_DIR), str(_V25_DIR), str(_LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import v11_core as core  # noqa: E402
import v11_eval  # noqa: E402
import v11_frontier as frontier  # noqa: E402
import v11_optim  # noqa: E402
import v26_arms  # noqa: E402
import run_v26_rocm  # noqa: E402
import v27_arms  # noqa: E402
import v27_optim  # noqa: E402

import rocm_fast as p2  # noqa: E402
import rocm_fast_pass3 as p3  # noqa: E402
import rocm_copy_pass3 as p3_copy  # noqa: E402
import rocm_optim_pass3 as p3_optim  # noqa: E402
import rocm_trunk_pass3 as p3_trunk  # noqa: E402
import rocm_kernels_pass3 as p3_hip  # noqa: E402
import attention_pass3 as p3_attn  # noqa: E402
import semantic_pass3 as p3_sem  # noqa: E402


# ---------------------------------------------------------------------------
# Generalized Pass 3 NorMuon Plan (supports W1/W5 arbitrary ld % 32 == 0)
# ---------------------------------------------------------------------------

class V27MuonPlan(p3_optim.MuonPlan):
    """Reuses Pass-3 HIP polar + P2 descriptors for any short in {64,256,512} & ld % 32 == 0."""

    def __init__(self, opt, *, symmetric=True, fused=True):
        p2._MuonPlan.__init__(self, opt, symmetric)
        self.fused = fused
        self.group_ids = tuple(id(g) for g in opt.param_groups)
        merged = {}
        for (r, ld, norm, cwd), rows in self.batches.items():
            short = {32: 64, 128: 256}.get(r, r)
            if short not in (64, 256, 512) or ld % 32 != 0 or not (norm and cwd):
                raise ValueError(f"unsupported V27 Muon shape: short={short}, ld={ld}")
            for p, _g, pos, row, m, n in rows:
                if not (
                    min(m, n) <= short
                    and max(m, n) <= ld
                    and pos + m * n <= p.numel()
                    and row + m <= p.numel() // n
                    and (m * n) % 4 == 0
                    and pos % 4 == 0
                ):
                    raise ValueError(f"invalid V27 Muon slice: shape={p.shape} m={m} n={n}")
            merged.setdefault((short, ld, norm, cwd), []).extend(rows)
        self.batches = merged


@torch.no_grad()
def v27_sinkhorn_step_gpu(opt_sink):
    """Run Pass-3 HIP Sinkhorn on <= 262,144 rows, exact PyTorch fallback on W1's 325,280-row table 0."""
    for group in opt_sink.param_groups:
        beta = float(group["momentum"])
        rate = float(group["lr"] * group["gamma"])
        wd = float(group["weight_decay"])
        for p in group["params"]:
            if p.grad is None:
                continue
            state = opt_sink.state[p]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                state["step"] = 0
            mom = state["momentum_buffer"]
            if wd == 0.0 and p.size(0) <= 262144 and p.numel() <= 16385 * 512:
                p3_optim.balanced_matrix(p, p.grad, mom, beta, rate)
            else:
                g = p.grad.float()
                mom.lerp_(g, 1.0 - beta)
                look = torch.lerp(g, mom, beta)
                direction = v11_optim.balance_direction(look)
                if wd:
                    src = v11_optim.cautious_source(p.data.float(), direction)
                    p.add_(src, alpha=-(rate * wd))
                p.add_(direction, alpha=-rate)
            state["step"] += 1


# ---------------------------------------------------------------------------
# Pass 3 V2.7 Forward / Backward Adapters (Zero Edits to kora_v2_local_lab)
# ---------------------------------------------------------------------------

def z1_semantic_pass3(self, h, info, bank, replay=None, layer=None, dynamic=None, ids=None, cache=None):
    """Pass-3 HIP Product + Select + WeightedRead with Z1 anti-death epilogue."""
    if not self.training or not h.is_cuda or cache is not None or replay is not None or dynamic is not None:
        return type(self).forward(self, h, info, bank, replay, layer, dynamic, ids, cache)
    with torch.autocast(h.device.type, enabled=False):
        z = self.pre(h.float())
        q = self.query(z).reshape(-1, 4, 2, 32).transpose(0, 1)
        a, b = F.normalize(q, dim=-1, eps=1.0e-8).unbind(2)
        tau = self.log_tau.clamp(math.log(2.0), math.log(32.0)).exp()[:, None, None]
        left = p3_sem.Product.apply(a, F.normalize(bank.k1, dim=-1)) * tau
        right = p3_sem.Product.apply(b, F.normalize(bank.k2, dim=-1)) * tau
        pair = F.normalize(torch.cat((a[..., :8], b[..., :8]), -1), dim=-1)
        d = p3_sem.Product.apply(pair, F.normalize(bank.u, dim=-1))
        term = d - d.mean(-1, keepdim=True)
        ids_s, raw_s = p3_sem.Select.apply(left.contiguous(), right.contiguous(), term.contiguous(), self.b1, self.b2)
        prob_s = raw_s.softmax(-1)
        bs, t = h.shape[:2]
        shape = (bs, t, 4, 4)
        idx = ids_s.transpose(0, 1).reshape(shape)
        prob = prob_s.transpose(0, 1).reshape(shape)
        raw = raw_s.transpose(0, 1).reshape(shape)
        q_bt = torch.cat((a, b), dim=-1).transpose(0, 1).reshape(bs, t, 4, 64)
        r_raw = p3_sem.WeightedRead.apply(bank.values.weight, idx, prob, self.offset).unflatten(-1, (4, 64))
    return self._epilogue(h, z, q_bt, r_raw, prob, raw, idx, info)


def exit_stage_v27(layer, z, shared, mid, ctrl, boundary: bool, use_z5: bool):
    e = layer.experts
    if e is not None and layer._fused_combine:
        moe = sys.modules[type(e).__module__]
        if use_z5:
            sh_hat = F.rms_norm(shared.detach().float(), (512,), eps=1e-5)
            z_route = (z.float() + (0.5 * torch.tanh(e.router_boost.float())) * sh_hat).reshape(-1, 512).contiguous()
        else:
            z_route = z.reshape(-1, 512)
        ids, prob, margin = moe.selection(z_route, e.router.weight, e.bias)
        (values, slot), counts, overflow, work = p2.grouped(
            z.reshape(-1, 512), ids, e.up, e.down, sorted_output=True
        )
        out, before, sms, rms = p2._HCExit.apply(
            mid, ctrl, shared.contiguous(), prob.contiguous(), values, slot, boundary
        )
        shape = z.shape[:-1]
        info = dict(
            ids=ids.view(*shape, 2),
            probs=prob.detach().view(*shape, 2),
            margin=margin.view(*shape),
            counts=counts,
            overflow=overflow,
            work=work,
            shared_ms=sms,
            routed_ms=rms,
        )
    else:
        delta, info = (e(z, shared, trial=False) if e is not None else (shared, None))
        out, before, _, _ = p2._HCExit.apply(mid, ctrl, delta.contiguous(), None, None, None, boundary)
    return out, before, info


def bridge_body_v27(layer, x, rope, allowed, i, value0, route, rel, change, before, flags: frozenset[str]):
    use_w2 = "w2" in flags
    use_z4 = "z4" in flags
    use_z5 = "z5" in flags
    b, t = rel.shape

    if use_w2:
        # W2: hc[0] uses cap=4.0 with Pass-2 HIP _ReadHC / _WriteHC; hc[1] stays on native HIP _stage + _HCExit
        x_in = x + (change - before).unsqueeze(-2)
        hc0 = layer.hc[0]
        logits0 = hc0.proj(F.rms_norm(x_in.flatten(-2), (1024,), eps=1e-5)).float()
        mix0, rd0, wr0, wr1 = logits0.split(1, -1)
        p0 = (mix0 + 3.0).sigmoid()
        a0 = rd0.sigmoid()
        w0 = hc0.cap * (hc0.k[0] * wr0 + hc0.b[0]).sigmoid()
        w1 = hc0.cap * (hc0.k[1] * wr1 + hc0.b[1]).sigmoid()
        h0 = p2._ReadHC.apply(x_in.contiguous(), a0.contiguous())
        z = layer.canon[0](layer.pre(h0), rel, None, i, 0)
        q, k, v, gate = p3_trunk.prepare_qkv(layer, z, rope, value0, route)
        if i == 0:
            value0 = v.view(b, t, 4, 64).transpose(1, 2)
        if use_z4:
            q = v27_arms.apply_z4_query_bands(layer, q.view(b, t, 8, 64), z).view_as(q).to(k.dtype).contiguous()
        a = p3_attn.Attention.apply(q, k, v, allowed.bounds, gate).view(b, t, 8, 64)
        if use_z4:
            a = v27_arms.apply_z4_sibling_decorr(layer, a)
        d = layer.out(a.flatten(2)).contiguous()
        carry = p2._WriteHC.apply(x_in.contiguous(), p0.contiguous(), w0.contiguous(), w1.contiguous(), d)
        h1, c2, mid = p2._stage(layer.hc[1], carry, strip=layer._hc_strip)
        z = layer.canon[1](layer.post(h1), rel, None, i, 1)
    else:
        z, c1, carry = p3_trunk.entry(layer, 0, x, rel, change=change, before=before)
        q, k, v, gate = p3_trunk.prepare_qkv(layer, z, rope, value0, route)
        if i == 0:
            value0 = v.view(b, t, 4, 64).transpose(1, 2)
        if use_z4:
            q = v27_arms.apply_z4_query_bands(layer, q.view(b, t, 8, 64), z).view_as(q).to(k.dtype).contiguous()
        a = p3_attn.Attention.apply(q, k, v, allowed.bounds, gate).view(b, t, 8, 64)
        if use_z4:
            a = v27_arms.apply_z4_sibling_decorr(layer, a)
        d = layer.out(a.flatten(2)).contiguous()
        z, c2, mid = p3_trunk.entry(layer, 1, carry, rel, c1, d)

    pre = layer.up(z)
    y = p3_trunk.Square.apply(pre) if pre.numel() % 8 == 0 else F.relu(pre).square()
    out, read, info = exit_stage_v27(layer, z, layer.down(y), mid, c2, boundary=True, use_z5=use_z5)
    return out, value0, info, read


def bridge_v27(model, ids, rel, allowed, draws, labels):
    flags = model.v27_flags
    if "p1" in flags:
        c3, a, b = v26_arms.history_ids_3(ids, None)
        mem = model.memory(a, b, ids, None if draws is None else draws[0], c3=c3)
    elif "w1" in flags or "w3" in flags:
        a, b = core.history_ids(ids, None)
        mem = model.memory(a, b, ids, None if draws is None else draws[0])
    else:
        a, b = core.history_ids(ids, None)
        mem = p3_copy.static_memory(model.memory, a, b, ids, None if draws is None else draws[0])

    rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
    x = model.emb(ids)
    if "z3" in flags:
        x = model.emb_adapter(x, ids, model.emb.weight)

    info = dict(semantic={}, depth={}, moe={}, address_replays=0)
    value0 = bank = None
    x = frontier.seed_streams(x, model.streams).contiguous()
    before = frontier.read_streams(x)

    for i, block in enumerate(model.layers):
        h = before
        if i % model.c.depth_stride == 0:
            anchor = F.rms_norm(h.float(), (model.c.d,), eps=1e-5).unsqueeze(-2)
            bank = anchor if bank is None else torch.cat((bank, anchor), -2)
        route = None
        if i:
            route = model.depth[str(i)]
            h, info["depth"][str(i)], bank = p3_trunk.Depth.apply(
                h, bank, route.query, route.identity_logit, False
            )
        if i in model.c.static_layers:
            h = model.memory.inject(h, mem, model.c.static_layers.index(i))
        if str(i) in model.semantic:
            detail = {}
            h = model.semantic[str(i)](h, detail, model.bank, None, str(i), None, ids, None)
            info["semantic"][str(i)] = detail
        x, value0, details, before = bridge_body_v27(
            block, x, rope, allowed, i, value0, route, rel, h.contiguous(), before, flags
        )
        if details is not None:
            info["moe"][str(i)] = details

    h_lm = model.final(p3.backout(model, x, bank))
    draw = None if draws is None else draws[1]
    if "p4" in flags:
        _, ptr_allowed = core.masks(ids, None, None)
        ptr = model.pointer(h_lm, ids, a, b, ptr_allowed, None, draw)
        mass_t = (ptr["alpha"] * (ptr["src"][:, None, :] == labels[:, :, None])).sum(-1)
        ptr["target_mass_tensor"] = mass_t
        ptr["target_mass"] = mass_t.detach()
        info["pointer"] = ptr
    else:
        info["pointer"] = run_v26_rocm.pointer_pass3_v26(
            model.pointer, h_lm, ids, a, b, rel, labels, draw, tile=p3_copy.COPY_TILE
        )
    if "h_delta" in info["pointer"]:
        h_lm = h_lm + info["pointer"]["h_delta"]
    return h_lm, info


def pass3_v27_objective(self, x, y, isolated=None, prepared=None, *, trial=False, draws=None):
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
        or x.size(1) % 64 != 0
    ):
        return self._v27_plain_objective(x, y, isolated, prepared, trial=trial, draws=draws)

    bounds = p3_attn.spans(x)
    rel = (torch.arange(x.numel(), device=x.device) - bounds[:, 0]).view_as(x)
    allowed = p3.Packed(None, bounds)
    labels = y.masked_fill(y == core.BOS, -100)
    h, info = bridge_v27(self, x, rel, allowed, draws, labels)
    anchor = self.anchor_buf
    z_val = float(self.z_loss_buf.item()) if "j2" in self.v27_flags else self.c.z_loss
    loss, parts = p3_copy.linear_ce(
        h, self.emb.weight[: core.V], labels, info["pointer"], anchor, z_val, p3_copy.CE_TILE
    )
    info.update(loss_parts=parts, draft_losses=loss.new_empty(0))
    return loss, info


class V27Pass3Runner:
    """Pass-3 ROCm training context for Kora v2.7 with clean restore for PyTorch evaluation."""

    def __init__(self, model, opt, micro_b: int = 6, accum: int = 2):
        self.model = model
        self.opt = opt
        self.micro_b = micro_b
        self.accum = accum
        self.flags = model.v27_flags
        self.options = p2.fast_options(micro_b)
        self.moe = sys.modules["v11_moe"]
        self.adam_peak = v11_optim.ADAM_PEAK
        self.last_counts = {}
        self._saved_methods = {}

        p3_hip.module()
        # Hide Z1 readers & W2 hc[0] from p2.configure while still configuring trunk options cleanly
        saved_sem = None
        if "z1" in self.flags or "w1" in self.flags:
            saved_sem = model.semantic
            model.semantic = torch.nn.ModuleDict()
        p2_opts = dataclasses.replace(
            self.options,
            witness=False,
            bag=("z1" not in self.flags and "w1" not in self.flags),
            depth=True,
            interlayer=False,
        )
        try:
            p2.configure(model, p2_opts)
        finally:
            if saved_sem is not None:
                model.semantic = saved_sem

        # Keep clean PyTorch forward/attention methods for eval/probes (training uses bridge_v27)
        for layer in model.layers:
            if hasattr(layer, "_plain_forward"):
                layer.forward = layer._plain_forward
            if hasattr(layer, "_plain_attention"):
                layer.attention = layer._plain_attention
            layer._gated_qkv = True

        for w in model.pointer.witness:
            self._saved_methods[("w", id(w))] = (w, "forward", w.forward)
            w.forward = types.MethodType(p3.dual_witness, w)

        if "z1" in self.flags:
            for r in model.semantic.values():
                self._saved_methods[("z1", id(r))] = (r, "forward", r.forward)
                r.forward = types.MethodType(z1_semantic_pass3, r)
        elif "w1" not in self.flags:
            for r in model.semantic.values():
                self._saved_methods[("sem_s", id(r))] = (r, "scores", r.scores)
                self._saved_methods[("sem_f", id(r))] = (r, "forward", r.forward)
                r.scores = types.MethodType(p3_sem.scores, r)
                r.forward = types.MethodType(p3_sem.forward, r)

        model._v27_plain_objective = model.objective
        model.objective = types.MethodType(pass3_v27_objective, model)
        self.muon = V27MuonPlan(opt.muon)
        self.use_d1 = "d1" in self.flags
        self.use_d2 = "d2" in self.flags
        self.use_d4 = "d4" in self.flags
        if self.use_d4:
            dev = model.emb.weight.device
            self.route_params, self.trunk_params = v27_optim.partition_d4_params(model, opt)
            self.route_clip = v27_optim.DisjointDeviceZClip(dev, max_clip=0.55)
            self.trunk_clip = v27_optim.DisjointDeviceZClip(dev, max_clip=0.85)
        else:
            self.route_params = self.trunk_params = None
            self.route_clip = self.trunk_clip = None

    def restore_for_eval(self):
        for obj, attr, orig in self._saved_methods.values():
            setattr(obj, attr, orig)
        self.model.objective = self.model._v27_plain_objective
        for layer in self.model.layers:
            if hasattr(layer, "_plain_forward"):
                layer.forward = layer._plain_forward
            if hasattr(layer, "_plain_attention"):
                layer.attention = layer._plain_attention
            if "w2" in self.flags:
                # Ensure W2 hc[0].forward is clean PyTorch CappedHyperConnection.forward
                layer.hc[0].forward = types.MethodType(v27_arms.CappedHyperConnection.forward, layer.hc[0])
                layer.hc[0].write = frontier.HyperConnection.write
        if hasattr(self.model, "_plain_features"):
            self.model.features = self.model._plain_features

    @contextlib.contextmanager
    def execute(self):
        from v11_semantic import Semantic

        with contextlib.ExitStack() as stack:
            stack.enter_context(p2.execution(self.model, self.options))
            if "z1" not in self.flags and "w1" not in self.flags:
                stack.enter_context(patch.object(Semantic, "select", p3_sem.selector(Semantic.select)))
            stack.enter_context(patch.object(self.moe, "dispatch", p3.eval_dispatch(self.moe.dispatch, self.model)))
            stack.enter_context(patch.object(self.moe, "selection", p3_trunk.router(self.moe.selection, self.model)))
            stack.enter_context(patch.object(p2, "_Grouped", p3_trunk.SquaredExperts))
            stack.enter_context(patch.object(p2, "packed_attention", p3.packed_attention))
            yield

    def step(self, x, y, step_1based: int, total_steps: int) -> tuple[float, float]:
        model, opt, flags = self.model, self.opt, self.flags
        lr_factor = v27_optim.schedule_factor_v27(step_1based, total_steps, flags)
        v27_optim.apply_v27_cooldown(model, opt, step_1based / total_steps, lr_factor)
        toks_per_step = x.numel()
        ctrl_lr = 0.0
        for group in opt.param_groups:
            mult = v27_optim.group_mult_v27(group, step_1based, total_steps, toks_per_step, flags)
            group["lr"] = lr_factor * self.adam_peak * mult
            if group.get("group") == "control":
                ctrl_lr = group["lr"]

        opt.zero_grad(set_to_none=True)
        valid = (y >= 0) & (y != core.BOS)
        denom = valid.sum().clamp_min(1)

        token = p2._update_casts.set({} if self.accum > 1 else None)
        counts, slots = {}, {}
        total_loss = 0.0
        try:
            for a_idx in range(self.accum):
                sl = slice(a_idx * self.micro_b, (a_idx + 1) * self.micro_b)
                keep = valid[sl]
                w_num = keep.sum()
                weight = w_num.double() / denom
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, info = model.objective(x[sl], y[sl])
                torch.cuda.synchronize()
                (loss * weight.float()).backward()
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

        if self.use_d4:
            gr = self.route_clip.step_clip_(self.route_params)
            gt = self.trunk_clip.step_clip_(self.trunk_params)
            gnorm_t = torch.hypot(gr, gt)
        else:
            gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.cuda.synchronize()

        self.muon.step()
        torch.cuda.synchronize()
        if opt.sinkhorn is not None:
            v27_optim.sinkhorn_step_v27(opt.sinkhorn, p3_optim, use_d1=self.use_d1)
        torch.cuda.synchronize()
        opt.adamw.step()
        if self.use_d2 and ctrl_lr > 0.0:
            v27_optim.d2_anchor_control_logits_(opt, ctrl_lr)
        torch.cuda.synchronize()

        with torch.no_grad():
            for key, count in counts.items():
                model.layers[int(key)].experts.commit(count)
            if len(model.semantic) > 0:
                full = {k: torch.cat(parts, dim=0) for k, parts in slots.items()}
                core.commit_readers(model.semantic, full, valid, True)
        torch.cuda.synchronize()
        self.last_counts = counts
        return float(total_loss.item()), float(gnorm_t.item())


# ---------------------------------------------------------------------------
# Train & Evaluate One Arm + Erosion Test
# ---------------------------------------------------------------------------

def erosion_metric(base_curve: list[dict], arm_curve: list[dict], total_steps: int) -> dict | None:
    if not base_curve or not arm_curve:
        return None
    b_map = {int(r["step"]): float(r["mix_bpb"]) for r in base_curve}
    mid_gaps, late_gaps = [], []
    for r in arm_curve:
        st = int(r["step"])
        if st not in b_map or st == 0:
            continue
        frac = st / max(total_steps, 1)
        gap = float(r["mix_bpb"]) - b_map[st]
        if 0.38 <= frac <= 0.72:
            mid_gaps.append(gap)
        if frac >= 0.68:
            late_gaps.append(gap)
    if not mid_gaps or not late_gaps:
        return None
    m_mid = float(np.mean(mid_gaps))
    m_late = float(np.mean(late_gaps))
    return dict(
        mid_40_70_gap=round(m_mid, 5),
        late_70_100_gap=round(m_late, 5),
        erosion=round(m_late - m_mid, 5),
        pass_no_erosion=bool((m_late - m_mid) <= 0.0005),
    )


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
    canon, flags = v27_arms.resolve_v27_arm(arm_token)
    tok_path = bundle["cache_dir"] / "tokenizer.json"
    model = v27_arms.build_v27_model(arm_token, seed=seed, tokenizer_path=tok_path).train().to(dev)
    opt = v27_optim.build_v27_optimizer(model, dev)
    runner = V27Pass3Runner(model, opt, micro_b=6, accum=2)

    sched = bundle["sched"]
    total_steps = sched.steps
    limit = total_steps if max_steps is None else min(total_steps, max_steps)
    if "d3" in flags:
        swa = v27_optim.HorizonCappedTriangularCPUSWA(total_steps)
    elif "j3" in flags:
        swa = v27_optim.GatedCPUSWA(total_steps)
    else:
        swa = None
    probe_obj = v11_eval.ValidationProbe(bundle["val"], bundle["lengths"], dev)
    eval_at = {round(i * limit / 10) for i in range(11)} if limit >= 100 else {0, limit}
    probe_curve = []

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    print(f"\n=== [{canon}] flags={sorted(flags)} seed={seed} steps={limit}/{total_steps} ===", flush=True)

    def run_probe_clean(step_i: int, tag: str = ""):
        from v11_semantic import Semantic

        was_sem = {}
        if "z1" not in flags and "w1" not in flags:
            for k, r in model.semantic.items():
                was_sem[k] = (r.scores, r.forward)
                r.scores = types.MethodType(Semantic.scores, r)
                r.forward = types.MethodType(Semantic.forward, r)
        elif "z1" in flags:
            for k, r in model.semantic.items():
                was_sem[k] = (None, r.forward)
                r.forward = types.MethodType(v27_arms.Z1Semantic.forward, r)
        was_hc0 = {}
        if "w2" in flags:
            for idx_l, blk in enumerate(model.layers):
                was_hc0[idx_l] = (blk.hc[0].forward, blk.hc[0].write)
                blk.hc[0].forward = types.MethodType(v27_arms.CappedHyperConnection.forward, blk.hc[0])
                blk.hc[0].write = frontier.HyperConnection.write
        try:
            res = probe_obj(model)
        finally:
            for k, (sc_fn, fw_fn) in was_sem.items():
                if sc_fn is not None:
                    model.semantic[k].scores = sc_fn
                model.semantic[k].forward = fw_fn
            for idx_l, (f_fn, w_fn) in was_hc0.items():
                model.layers[idx_l].hc[0].forward = f_fn
                model.layers[idx_l].hc[0].write = w_fn
        return dict(step=step_i, tag=tag, **res)

    if 0 in eval_at and limit >= 100:
        probe_curve.append(run_probe_clean(0, "init"))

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
            loss_v, gnorm_v = runner.step(x, y, j + 1, total_steps)
            dt = time.perf_counter() - st
            dt_ms = dt * 1000.0
            if not (math.isfinite(loss_v) and math.isfinite(gnorm_v) and gnorm_v > 0.0):
                raise FloatingPointError(f"{canon} step {j + 1}: nonfinite loss={loss_v} gnorm={gnorm_v}")
            counts = torch.stack(list(runner.last_counts.values())).cpu()
            exp_valid = int(sched.valid[j])
            if counts.shape != (len(model.sites), 12) or not bool((counts.sum(-1) == 2 * exp_valid).all()):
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

    runner.restore_for_eval()
    model.eval()

    swa_report = None
    if swa is not None and limit == total_steps:
        raw_p = probe_curve[-1]["mix_bpb"] if probe_curve else probe_obj(model)["mix_bpb"]
        swa_report = swa.evaluate_and_gate(model, raw_p, lambda: probe_obj(model)["mix_bpb"])
        print(
            f"  [J3 SWA gate] accepted={swa_report['accepted']} raw={swa_report['raw_bpb']:.5f} "
            f"swa={swa_report['swa_bpb']:.5f} snaps={swa_report['snapshots']}",
            flush=True,
        )

    diag = v27_arms.v27_diagnostics(model)

    nat = None
    benches = None
    if limit >= 50:
        t_ev = time.perf_counter()
        overwrite = v11_eval.overwrite_docs(bundle["tok"])
        nat = v11_eval.natural(
            model, bundle["val"], bundle["rare"], bundle["lengths"], dev, bs=8, guard=True, overwrite=overwrite
        )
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
                benches[bkey] = run_v26_rocm.benchmark_with_items(model, bkey, tasks[bkey], dev, bs=16)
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
        torch.save(dict(arm=canon, flags=sorted(flags), seed=seed, state_dict=model.state_dict()), save_ckpt)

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
        flags=sorted(flags),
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
    parser = argparse.ArgumentParser(description="Kora v2.7 (Wave 11) Local RX 7900 XTX ROCm Pass 3 Arena")
    parser.add_argument("--mib", type=int, choices=(64, 256), default=64)
    parser.add_argument("--seed", type=int, default=v27_arms.SEED)
    parser.add_argument("--steps", type=int, default=None, help="Cap steps (e.g. 12 for GPU throughput smoke test)")
    parser.add_argument("--arms", nargs="+", required=True, help="List of Kora v2.7 arms or CUSTOM:... specs")
    parser.add_argument("--base-key", type=str, default="V26_J3", help="Reference arm key for paired bootstrap & erosion")
    parser.add_argument("--import-base-from", type=Path, default=None, help="Optional prior results.json to import base arm")
    parser.add_argument("--benchmarks", action="store_true", help="Run all 6 real downstream benchmarks")
    parser.add_argument("--save-ckpts", action="store_true", help="Save .pt checkpoints for each arm")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for results.json")
    parser.add_argument("--log-every", type=int, default=200)
    args = parser.parse_args()

    dev_info = p3.prepare_device(cap=13.5)
    p3_hip.qualified_path()
    bundle = run_v26_rocm.load_arena_data(args.mib, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    res_path = args.out / "results.json"

    if res_path.exists():
        archive = json.loads(res_path.read_text(encoding="utf-8"))
    else:
        archive = dict(
            device=dev_info,
            mib=args.mib,
            seed=args.seed,
            base_key=args.base_key,
            schedule_sha=bundle["sched"].sha256,
            cache_digest=bundle["cache_digest"],
            steps_total=bundle["sched"].steps,
            tokens_total=bundle["sched"].tokens,
            arms={},
            bootstrap_vs_base={},
            erosion_vs_base={},
        )

    if args.import_base_from is not None and args.base_key not in archive["arms"]:
        prior = json.loads(args.import_base_from.read_text(encoding="utf-8"))
        if prior.get("schedule_sha") == bundle["sched"].sha256 and args.base_key in prior.get("arms", {}):
            archive["arms"][args.base_key] = prior["arms"][args.base_key]
            print(f"Imported exact matching baseline {args.base_key} from {args.import_base_from}", flush=True)

    for arm_tok in args.arms:
        canon, _ = v27_arms.resolve_v27_arm(arm_tok)
        key = canon if args.seed == v27_arms.SEED else f"{canon}_s{args.seed}"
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

        bk = args.base_key if args.base_key in archive["arms"] else (
            f"{args.base_key}_s{args.seed}" if f"{args.base_key}_s{args.seed}" in archive["arms"] else None
        )
        if bk and archive["arms"][bk].get("natural") is not None:
            base_nat = archive["arms"][bk]["natural"]
            base_curve = archive["arms"][bk].get("probe_curve", [])
            for ak, arec in archive["arms"].items():
                if ak != bk and arec.get("natural") is not None:
                    archive["bootstrap_vs_base"][ak] = run_v26_rocm.paired_bootstrap_vs_base(base_nat, arec["natural"])
                    er = erosion_metric(base_curve, arec.get("probe_curve", []), bundle["sched"].steps)
                    if er is not None:
                        archive["erosion_vs_base"][ak] = er
        tmp = res_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(archive, indent=2), encoding="utf-8")
        tmp.replace(res_path)

    print("\n================ WAVE 11 KORA V2.7 SUMMARY ================", flush=True)
    bk = args.base_key if args.base_key in archive["arms"] else None
    base_mix = archive["arms"][bk]["natural"]["weighted_bpb"] if (bk and archive["arms"][bk].get("natural")) else None
    for ak, r in archive["arms"].items():
        if r.get("natural"):
            mix = r["natural"]["weighted_bpb"]
            dm = (mix - base_mix) if base_mix is not None else 0.0
            pb = archive["bootstrap_vs_base"].get(ak, {}).get("mix_bpb", {}).get("p_better")
            pb_s = f" p={pb:.3f}" if pb is not None else ""
            er = archive.get("erosion_vs_base", {}).get(ak)
            er_s = f" er={er['erosion']:+.5f}" if er else ""
            print(
                f"{ak:24s} Mix={mix:.5f} ({dm:+.5f}{pb_s}{er_s}) "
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
                f"{ak:24s} SMOKE loss={r['last_loss']:.5f} gnorm={r['last_gnorm']:.4f} "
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
