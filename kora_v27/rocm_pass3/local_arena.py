"""Step 18: Kora v2.5 Local AMD RX 7900 XTX Frontier Arena (F0-F4).

Runs clean, zero-leakage controlled architectural ablations on top of the
frozen Kora v2 MoE baseline (E4_MoE_NoMTP) locally on AMD ROCm (0 cloud CU),
using the verified bytejepa-frontier-1 export under --cache-root.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
import arena_cache

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kora_v2_freeze"))
sys.path.insert(0, str(ROOT / "kora_v21"))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import v11_core
import v11_eval
import v11_fast
import v11_frontier
import v11_models
import v11_moe
import v11_optim
import v7_data

import rocm_fast


# Frozen pilot schedule, kept independent of its plotting dependencies.
def schedule_factor(step, steps):
    """The one-based arena warmup and cosine decay to 10%."""
    warm = max(1, min(steps // 3, max(50, round(0.03 * steps))))
    return min(1.0, step / warm) * (
        0.55 + 0.45 * math.cos(math.pi * max(0, step - warm) / max(1, steps - warm))
    )

NAMES = (
    "F0_KoraV2_Freeze",
    "F1_PostMoE_FastWeight",
    "F2_SharedExpertGate",
    "F3_DeepSeek_SigmoidMoE",
    "F4_CanonKV",
    "F5_Combo",
)

MIX = {"en": 45, "cosmo": 30, "code": 25}
MIB = 1024**2


def _cpu_reference(module, x):
    # Match the frozen v11 inference oracle. Ragged expert counts affect FP32
    # reduction order even when only masked tokens change assignment.
    return (not module.training and not torch.is_grad_enabled()
            and x.device.type == "cpu" and x.dtype == torch.float32)


def _make_shared_gated_forward(experts_mod: v11_moe.RoutedExperts):
    def forward(z, shared, *, trial=False):
        shape, d = z.shape[:-1], z.size(-1)
        x = z.reshape(-1, d)
        ids, prob, margin = v11_moe.selection(
            x, experts_mod.router.weight, experts_mod.bias, reference=_cpu_reference(experts_mod, x)
        )
        values, counts, overflow, work = v11_moe.dispatch(
            x, ids, experts_mod.up, experts_mod.down, experts_mod.path, capacity=experts_mod.capacity,
            trial=trial, reference=_cpu_reference(experts_mod, x),
        )
        routed = (v11_moe.TOP_K * (prob.unsqueeze(-1) * values.float()).sum(1)).reshape(*shape, d)
        sg = 2.0 * torch.sigmoid(experts_mod.shared_gate(z).float())
        shared_f = shared.float() * sg
        result = shared_f + routed
        with torch.no_grad():
            details = dict(
                ids=ids.view(*shape, v11_moe.TOP_K),
                probs=prob.detach().view(*shape, v11_moe.TOP_K),
                margin=margin.view(*shape),
                counts=counts,
                overflow=overflow,
                work=work,
                shared_ms=shared_f.detach().square().mean(-1),
                routed_ms=routed.detach().square().mean(-1),
            )
        return result, details

    return forward


def _make_sigmoid_moe_forward(experts_mod: v11_moe.RoutedExperts):
    def forward(z, shared, *, trial=False):
        shape, d = z.shape[:-1], z.size(-1)
        x = z.reshape(-1, d)
        with torch.autocast(x.device.type, enabled=False):
            logits = F.linear(x.float(), experts_mod.router.weight.float())
            scores = torch.sigmoid(logits)
            adjusted = scores.detach() + experts_mod.bias
            first = adjusted.argmax(-1, keepdim=True)
            remaining = adjusted.scatter(-1, first, -torch.inf)
            second = remaining.argmax(-1, keepdim=True)
            ids = torch.cat((first, second), -1)
            picked = scores.gather(-1, ids)
            prob = picked / picked.sum(-1, keepdim=True).clamp_min(1e-8)
            third = remaining.scatter(-1, second, -torch.inf).amax(-1)
            margin = adjusted.gather(-1, second).squeeze(-1) - third
        values, counts, overflow, work = v11_moe.dispatch(
            x, ids, experts_mod.up, experts_mod.down, experts_mod.path, capacity=experts_mod.capacity,
            trial=trial, reference=_cpu_reference(experts_mod, x),
        )
        scale = experts_mod.routed_scale.float().clamp(0.25, 8.0)
        routed = (scale * (prob.unsqueeze(-1) * values.float()).sum(1)).reshape(*shape, d)
        shared_f = shared.float()
        result = shared_f + routed
        with torch.no_grad():
            details = dict(
                ids=ids.view(*shape, v11_moe.TOP_K),
                probs=prob.detach().view(*shape, v11_moe.TOP_K),
                margin=margin.view(*shape),
                counts=counts,
                overflow=overflow,
                work=work,
                shared_ms=shared_f.detach().square().mean(-1),
                routed_ms=routed.detach().square().mean(-1),
            )
        return result, details

    return forward


def _make_sigmoid_commit(experts_mod: v11_moe.RoutedExperts):
    @torch.no_grad()
    def commit(counts):
        if not experts_mod.training:
            return
        c = counts.float()
        denominator = c.sum()
        r = (len(experts_mod.bias) * c / denominator.clamp_min(1.0) - 1.0).clamp(-1.0, 4.0)
        ema = 0.85 * experts_mod.ema + 0.15 * r
        # Calibrated step for sigmoid affinity space (0, 1)
        update = experts_mod.bias - 0.005 * torch.tanh(2.0 * ema)
        b = (update - update.mean()).clamp(-1.5, 1.5)
        experts_mod.ema.copy_(torch.where(denominator > 0, ema, experts_mod.ema))
        experts_mod.bias.copy_(torch.where(denominator > 0, b, experts_mod.bias))

    return commit


def _patch_canon_kv(block: v11_frontier.FrontierBlock):
    kv_dim = block.c.kv * block.c.head
    block.canon_k = v11_frontier.CanonConv(kv_dim)
    block.canon_v = v11_frontier.CanonConv(kv_dim)

    def attn_with_canon_kv(z, rope, allowed, cache, i, value0, route, rel):
        c = block.c
        q = block.q(z).unflatten(-1, (c.heads, c.head))
        k_raw, v_raw = block.kv(z).chunk(2, -1)
        k_c = block.canon_k(k_raw, rel, None, i, 0).unflatten(-1, (c.kv, c.head))
        v_c = block.canon_v(v_raw, rel, None, i, 1).unflatten(-1, (c.kv, c.head))
        q = block.rotate(block.qn(q).to(v_c.dtype), rope).transpose(1, 2)
        k = block.rotate(block.kn(k_c).to(v_c.dtype), rope).transpose(1, 2)
        v = v_c.transpose(1, 2)
        if i == 0:
            value0 = v
        elif route is not None:
            mix = route.value_logits.sigmoid().to(v.dtype).view(1, -1, 1, 1)
            v = torch.lerp(v, value0, mix)
        a = v11_core.tile_attention(
            q, k, v,
            is_causal=allowed is None,
            attn_mask=None if allowed is None else allowed[:, None],
            training=block.training,
        )
        return a.transpose(1, 2), value0

    def fwd_with_canon_kv(x, rope, allowed, cache, i, value0, route, rel, *, trial=False):
        h, c1 = block.hc[0](x)
        z = block.canon[0](block.pre(h), rel, cache, i, 0)
        a, value0 = attn_with_canon_kv(z, rope, allowed, cache, i, value0, route, rel)
        a = a * v11_core.gate_sigmoid(block, block.output_gate(z)).unsqueeze(-1)
        x = block.hc[0].write(x, c1, block.out(a.flatten(2)))
        h, c2 = block.hc[1](x)
        z = block.canon[1](block.post(h), rel, cache, i, 1)
        delta, info = block.mlp(z), None
        if block.experts is not None:
            delta, info = block.experts(z, delta, trial=trial)
        return block.hc[1].write(x, c2, delta), value0, info

    block.forward = fwd_with_canon_kv


def _patch_post_moe_fastweight(model: v11_models.Model):
    """Attach 16 KiB Online FastWeight AFTER L10 (zero MoE routers downstream!),
    reusing L9 semantic reader's q & out projections (zero new matrices)."""
    model.post_fast = v11_fast.FastWeight(model.c)
    # Multi-timescale init: 2 fast heads (~0.85) + 2 slow heads (~0.992)
    with torch.no_grad():
        model.post_fast.decay.copy_(torch.tensor([0.0, 0.8, 3.2, 4.8]))

    orig_features = model.features

    def features_post_fast(x, cache=None, isolated=None, *, stable_decode=False, prepared=None, addresses_only=False, trial=False, draws=None):
        if cache is not None:
            raise NotImplementedError("local arena evaluates via full-window forward")
        ids = x
        a, b = v11_core.history_ids(ids, None)
        rel, allowed = prepared if prepared is not None else v11_core.masks(ids, None, isolated)
        local = v11_core.sliding_mask(allowed, ids, None, model.window) if model.local_layers else None
        rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
        x_emb = model.emb(ids)
        mem = model.memory(a, b, ids, None if draws is None else draws[0])
        info = dict(semantic={}, depth={}, moe={}, address_replays=0)
        value0 = checkpoints = None
        streams = v11_frontier.seed_streams(x_emb, model.streams)
        for i, block in enumerate(model.layers):
            h = v11_frontier.read_streams(streams)
            before = h
            if i % model.c.depth_stride == 0:
                anchor = F.rms_norm(h.float(), (model.c.d,), eps=1e-5).unsqueeze(-2)
                checkpoints = anchor if i == 0 else torch.cat((checkpoints, anchor), -2)
            route = None
            if i:
                route = model.depth[str(i)]
                h, info["depth"][str(i)] = route(h, checkpoints)
            if i in model.c.static_layers:
                h = model.memory.inject(h, mem, model.c.static_layers.index(i))
            if str(i) in model.semantic:
                detail = {}
                h = model.semantic[str(i)](h, detail, model.bank, None, str(i), None, ids, None)
                info["semantic"][str(i)] = detail
            if i == 11:
                # Post-MoE online FastWeight injection BEFORE final dense layer L11 (0 MoE routers downstream!)
                sem_ref = model.semantic[str(model.c.readers[-1])]
                with torch.autocast(h.device.type, enabled=False):
                    z = sem_ref.pre(h.float())
                    q = sem_ref.query(z).reshape(-1, model.c.sem_heads, 2, model.c.sem_key).transpose(0, 1)
                    q0, _ = F.normalize(q, dim=-1, eps=1e-8).unbind(2)
                    fw_val = model.post_fast(z, q0, ids, None)
                h = h + sem_ref.out(fw_val.to(h.dtype))
            streams = streams + (h - before).unsqueeze(-2)
            block_mask = local if i in model.local_layers else allowed
            streams, value0, details = block(streams, rope, block_mask, None, i, value0, route, rel, trial=trial)
            if details is not None:
                info["moe"][str(i)] = details
        h = model.final(v11_frontier.read_streams(streams))
        info["pointer"] = model.pointer(
            h, ids, a, b, allowed, None, None if draws is None else draws[1]
        )
        return h, info

    model.features = features_post_fast


def build_model(name: str, seed: int = 4829, combo_flags: tuple[str, ...] = ()) -> v11_models.Model:
    torch.manual_seed(seed)
    m = v11_models.Model("E4_MoE_NoMTP")
    m.arena_name = name
    flags = set(combo_flags)
    if name == "F1_PostMoE_FastWeight":
        flags.add("post_fast")
    elif name == "F2_SharedExpertGate":
        flags.add("shared_gate")
    elif name == "F3_DeepSeek_SigmoidMoE":
        flags.add("sigmoid_moe")
    elif name == "F4_CanonKV":
        flags.add("canon_kv")

    if "post_fast" in flags:
        _patch_post_moe_fastweight(m)
    if "shared_gate" in flags:
        for blk in m.layers:
            if blk.experts is not None:
                blk.experts.shared_gate = v11_core.Linear(m.c.d, 1, bias=False)
                nn.init.zeros_(blk.experts.shared_gate.weight)
                blk.experts.forward = _make_shared_gated_forward(blk.experts)
    if "sigmoid_moe" in flags:
        for blk in m.layers:
            if blk.experts is not None:
                blk.experts.routed_scale = nn.Parameter(torch.tensor(float(v11_moe.TOP_K)))
                blk.experts.forward = _make_sigmoid_moe_forward(blk.experts)
                blk.experts.commit = _make_sigmoid_commit(blk.experts)
    if "canon_kv" in flags:
        for blk in m.layers:
            _patch_canon_kv(blk)

    m.configure_dispatch("tiled")
    return m


def verify_zero_leakage(names: list[str], dev: torch.device, combo_flags: tuple[str, ...] = ()):
    """Strict pre-flight check: exact 0.0 future leakage and exact 0.0 cross-BOS leakage on CPU."""
    print("=== PRE-FLIGHT CAUSALITY & BOS ISOLATION AUDIT (STRICT 0.0 ON CPU) ===", flush=True)
    cpu = torch.device("cpu")
    checks = {}
    for name in names:
        m = build_model(name, seed=1234, combo_flags=combo_flags).to(cpu)
        m.configure_dispatch("exact")
        m.eval()
        with torch.no_grad():
            x1 = torch.randint(0, v11_core.V, (2, 64), device=cpu)
            x1[:, 0] = v11_core.BOS
            x1[:, 32] = v11_core.BOS
            x2 = x1.clone()
            # Future edit at pos >= 40 must not change logits at pos < 40
            x2[:, 40:] = torch.randint(0, v11_core.V, (2, 24), device=cpu)
            p1, _ = m(x1)
            p2, _ = m(x2)
            future_err = (p1[:, :40] - p2[:, :40]).abs().max().item()

            # Cross-BOS edit in doc 0 (pos 1..31) must not change doc 1 (pos 32..63)
            x3 = x1.clone()
            x3[:, 1:32] = torch.randint(0, v11_core.V, (2, 31), device=cpu)
            p3, _ = m(x3)
            bos_err = (p1[:, 32:] - p3[:, 32:]).abs().max().item()

            n_params = sum(p.numel() for p in m.parameters())
            print(f"  {name:26s} | params={n_params:,} | future_leak={future_err:.2e} | bos_leak={bos_err:.2e}", flush=True)
            assert future_err == 0.0, f"FUTURE LEAK in {name}: {future_err}"
            assert bos_err == 0.0, f"BOS LEAK in {name}: {bos_err}"
            checks[name] = dict(parameters=n_params, future_max_abs=future_err, cross_bos_max_abs=bos_err)
        del m
        gc.collect()
    return checks


def load_local_cache(cache_root: Path, train_mib: int):
    _, digest, (tok, train_ids, val_ids, bench, meta) = arena_cache.generation(v7_data, cache_root, train_mib)
    byte_tbl = v7_data.byte_table(tok)
    lengths = np.array([len(b) for b in byte_tbl], dtype=np.int64)

    # Optionally slice prefix of each domain to exact train_mib (< 256) for fast screening
    if train_mib < 256:
        goals = {k: train_mib * MIB * w // 100 for k, w in MIX.items()}
        sliced = {}
        for k, docs in train_ids.items():
            acc, out = 0, []
            for d in docs:
                out.append(d)
                acc += int(lengths[d].sum())
                if acc >= goals[k]:
                    break
            sliced[k] = out
        train_ids = sliced

    rare, _ = v7_data.rare_set(train_ids)
    return tok, byte_tbl, train_ids, val_ids, bench, rare, meta, digest


def build_val_probe(val_ids, byte_tbl, max_windows_per_dom: int = 8):
    """Fixed small validation probe for fast tracking during training."""
    probe = {}
    for k, docs in val_ids.items():
        windows = []
        for d in docs:
            if len(d) < 32:
                continue
            x = np.full(1024, v11_core.BOS, dtype=np.int64)
            y = np.full(1024, -100, dtype=np.int64)
            n = min(len(d), 1024)
            x[1:n] = d[: n - 1]
            y[:n] = d[:n]
            nbytes = sum(len(byte_tbl[int(t)]) for t in d[:n])
            windows.append((x, y, nbytes))
            if len(windows) >= max_windows_per_dom:
                break
        probe[k] = windows
    return probe


@torch.no_grad()
def eval_probe(model, probe, dev):
    model.eval()
    dom_bpb = {}
    for k, windows in probe.items():
        xs = torch.tensor(np.stack([w[0] for w in windows]), device=dev, dtype=torch.long)
        ys = torch.tensor(np.stack([w[1] for w in windows]), device=dev, dtype=torch.long)
        total_bytes = sum(w[2] for w in windows)
        total_nats = 0.0
        for s in range(0, len(xs), 4):
            xb, yb = xs[s : s + 4], ys[s : s + 4]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, info = model.features(xb)
                base_nll, peak = v11_core.chunked_ce(h, model.emb.weight[: v11_core.V], yb, chunk=512, confidence=True)
                gate, enabled, _ = v11_core.apply_confidence(info["pointer"], peak)
                mass = v11_core.target_mass(info["pointer"], yb.clamp_min(0))
                nll = v11_core.mix_nll(base_nll, mass, gate, enabled)
                total_nats += nll.masked_fill(yb < 0, 0.0).sum().item()
        dom_bpb[k] = (total_nats / math.log(2.0)) / max(1, total_bytes)
    mix = sum(MIX[k] * dom_bpb[k] for k in MIX) / 100.0
    model.train()
    return mix, dom_bpb


@torch.no_grad()
def eval_full_domains(model, val_ids, byte_tbl, rare, dev, batch_size: int = 4):
    """Exact per-document BPB and Repeat-Rare BPB across all 4 held-out domains (for paired bootstrap)."""
    model.eval()
    lengths = np.array([len(b) for b in byte_tbl], dtype=np.int64)
    out = {}
    for k, docs in val_ids.items():
        doc_nats, doc_bytes, doc_rnats, doc_rbytes = [], [], [], []
        # Pack into fixed windows of 1024 per doc (same stride as v11_eval)
        chunk_x, chunk_y, chunk_meta = [], [], []
        for di, d in enumerate(docs):
            rep = v7_data.repeats(d, rare)
            for start in range(0, len(d), 1024):
                seg = d[start : start + 1024]
                seg_r = rep[start : start + 1024]
                x = np.full(1024, v11_core.BOS, dtype=np.int64)
                y = np.full(1024, -100, dtype=np.int64)
                rmask = np.zeros(1024, dtype=bool)
                n = len(seg)
                if start == 0:
                    x[1:n] = seg[:-1]
                else:
                    x[0] = d[start - 1]
                    x[1:n] = seg[:-1]
                y[:n] = seg
                rmask[:n] = seg_r
                chunk_x.append(x)
                chunk_y.append(y)
                chunk_meta.append((di, n, int(lengths[seg].sum()), rmask, int(lengths[seg[seg_r]].sum())))
        per_doc_n = np.zeros(len(docs), dtype=np.float64)
        per_doc_b = np.zeros(len(docs), dtype=np.int64)
        per_doc_rn = np.zeros(len(docs), dtype=np.float64)
        per_doc_rb = np.zeros(len(docs), dtype=np.int64)

        for s in range(0, len(chunk_x), batch_size):
            xb = torch.tensor(np.stack(chunk_x[s : s + batch_size]), device=dev, dtype=torch.long)
            yb = torch.tensor(np.stack(chunk_y[s : s + batch_size]), device=dev, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, info = model.features(xb)
                base_nll, peak = v11_core.chunked_ce(h, model.emb.weight[: v11_core.V], yb, chunk=512, confidence=True)
                gate, enabled, _ = v11_core.apply_confidence(info["pointer"], peak)
                mass = v11_core.target_mass(info["pointer"], yb.clamp_min(0))
                nll = v11_core.mix_nll(base_nll, mass, gate, enabled).masked_fill(yb < 0, 0.0).cpu().numpy()
            for j, (di, n, nb, rmask, rnb) in enumerate(chunk_meta[s : s + batch_size]):
                per_doc_n[di] += float(nll[j, :n].sum())
                per_doc_b[di] += nb
                if rnb > 0:
                    per_doc_rn[di] += float(nll[j, rmask].sum())
                    per_doc_rb[di] += rnb
        bpb = float((per_doc_n.sum() / math.log(2.0)) / max(1, per_doc_b.sum()))
        rbpb = float((per_doc_rn.sum() / math.log(2.0)) / max(1, per_doc_rb.sum()))
        out[k] = dict(
            bpb=bpb,
            rare_bpb=rbpb,
            docs=len(docs),
            per_doc_nats=per_doc_n.tolist(),
            per_doc_bytes=per_doc_b.tolist(),
        )
    mix_bpb = sum(MIX[k] * out[k]["bpb"] for k in MIX) / 100.0
    rare_bpb = sum(MIX[k] * out[k]["rare_bpb"] for k in MIX) / 100.0
    model.train()
    return mix_bpb, rare_bpb, out


def paired_bootstrap_mix(dom_a: dict, dom_b: dict, draws: int = 5000, seed: int = 4829):
    """Stratified 5,000-draw paired document bootstrap for Mix BPB (b - a; negative favors b)."""
    rng = np.random.default_rng(seed)
    deltas = np.zeros(draws, dtype=np.float64)
    for k, w in MIX.items():
        na = np.asarray(dom_a[k]["per_doc_nats"], dtype=np.float64)
        nb = np.asarray(dom_b[k]["per_doc_nats"], dtype=np.float64)
        by = np.asarray(dom_a[k]["per_doc_bytes"], dtype=np.float64)
        n = len(na)
        if (na.shape != nb.shape or na.shape != by.shape or not len(by)
                or not np.array_equal(by, dom_b[k]["per_doc_bytes"]) or (by <= 0).any()):
            raise ValueError(f"{k}: unpaired Wave 8 validation documents")
        idx = rng.integers(0, n, size=(draws, n))
        ba = (na[idx].sum(1) / math.log(2.0)) / by[idx].sum(1)
        bb = (nb[idx].sum(1) / math.log(2.0)) / by[idx].sum(1)
        deltas += (w / 100.0) * (bb - ba)
    point = sum((MIX[k] / 100.0) * (dom_b[k]["bpb"] - dom_a[k]["bpb"]) for k in MIX)
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return dict(delta=float(point), ci95=[float(lo), float(hi)])


def lr_factor(step: int, total: int) -> float:
    warm = max(20, int(0.05 * total))
    if step < warm:
        return (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def train_one(name: str, schedule: v7_data.PackedSchedule, probe, val_ids, byte_tbl, rare, dev, *, seed: int, micro_b: int, accum: int, combo_flags: tuple[str, ...] = (), options=None):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    m = build_model(name, seed=seed, combo_flags=combo_flags).to(dev)
    options = rocm_fast.for_model(m, options or rocm_fast.select_options(None, micro_b))
    rocm_fast.configure(m, options)
    print(f"[{name}] Execution settings: {options}", flush=True)
    adam, muon = v11_optim.partition(m)
    balanced = v11_optim.sink_groups(m, adam)
    opt = v11_optim.HybridOptimizer(adam, muon, dev, balanced)

    steps = schedule.steps
    probe_every = max(1, steps // 10)
    probes = []

    p0_mix, p0_dom = eval_probe(m, probe, dev)
    probes.append(dict(step=0, tokens=0, seconds=0.0, mix_bpb=p0_mix, domains=p0_dom))
    print(f"\n[{name}] START | params={sum(p.numel() for p in m.parameters()):,} | steps={steps} ({schedule.tokens:,} tok) | step0_probe={p0_mix:.5f}", flush=True)

    update = rocm_fast.Step(m, opt, micro_b, accum, options)
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    probe_seconds = warmup_s = 0.0
    warmup_steps = 20 if steps > 20 else 0
    route_totals = {}
    with rocm_fast.execution(m, options):
        for step in range(steps):
            x_full, y_full = schedule.get(step, dev)
            step_loss, gnorm = update(x_full, y_full, schedule_factor(step + 1, steps), schedule.x[step])
            for key, counts in update.last_counts.items():
                if key in route_totals:
                    route_totals[key].add_(counts)
                else:
                    route_totals[key] = counts.clone()
            if step + 1 == warmup_steps:
                torch.cuda.synchronize()
                warmup_s = time.perf_counter() - t0 - probe_seconds
            if (step + 1) % probe_every == 0 or step + 1 == steps:
                torch.cuda.synchronize()
                started = time.perf_counter()
                el = started - t0 - probe_seconds
                loss_value, grad_value = float(step_loss), float(gnorm)
                if not math.isfinite(loss_value) or not math.isfinite(grad_value):
                    raise ArithmeticError(f"Nonfinite training result in {name} at step {step + 1}")
                pmix, pdom = eval_probe(m, probe, dev)
                tok_done = int(schedule.valid[:step + 1].sum())
                tok_s = tok_done / max(1e-6, el)
                probes.append(dict(step=step+1, tokens=tok_done, seconds=el, mix_bpb=pmix, domains=pdom,
                                   loss=loss_value, grad_norm_before_clip=grad_value))
                print(
                    f"  [{name}] step {step+1:4d}/{steps} | loss={loss_value:.3f} g={grad_value:.2f} | "
                    f"probe Mix={pmix:.5f} Code={pdom['code']:.4f} Wiki={pdom['wiki']:.4f} | "
                    f"{tok_s/1000:.1f}K tok/s ({el:.0f}s)", flush=True,
                )
                torch.cuda.synchronize()
                probe_seconds += time.perf_counter() - started

    torch.cuda.synchronize()
    train_s = time.perf_counter() - t0 - probe_seconds
    steady_tok_s = (schedule.tokens - int(schedule.valid[:warmup_steps].sum())) / max(1e-6, train_s - warmup_s)
    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
    peak_resv = torch.cuda.max_memory_reserved() / 1024**3

    print(f"  [{name}] Full held-out eval (EN/Cosmo/Code/Wiki + Rare)...", flush=True)
    te0 = time.perf_counter()
    mix_bpb, rare_bpb, dom_full = eval_full_domains(m, val_ids, byte_tbl, rare, dev, batch_size=4)
    eval_s = time.perf_counter() - te0

    # Count valid assignments directly, independently of EMA state.
    moe_diag = {}
    for idx, blk in enumerate(m.layers):
        if blk.experts is not None:
            totals = route_totals[str(idx)].cpu()
            if int(totals.sum()) != v11_moe.TOP_K * schedule.tokens:
                raise RuntimeError(f"Lost valid routes at layer {idx}")
            moe_diag[str(idx)] = dict(
                assignments=totals.tolist(),
                dead_experts=int((totals == 0).sum()),
                max_over_mean=float(totals.max() / totals.float().mean()),
                bias_min=round(float(blk.experts.bias.min().item()), 4),
                bias_max=round(float(blk.experts.bias.max().item()), 4),
                ema_abs_max=round(float(blk.experts.ema.abs().max().item()), 4),
            )
            if hasattr(blk.experts, "routed_scale"):
                moe_diag[str(idx)]["routed_scale"] = round(float(blk.experts.routed_scale.item()), 4)

    fw_diag = None
    if hasattr(m, "post_fast"):
        a, b, g = m.post_fast.controls()
        fw_diag = dict(
            alpha=[round(float(x), 4) for x in a.detach().cpu()],
            beta=[round(float(x), 4) for x in b.detach().cpu()],
            gate=[round(float(x), 4) for x in g.detach().cpu()],
        )

    print(
        f"==> [{name}] DONE | Mix={mix_bpb:.5f} Rare={rare_bpb:.5f} | "
        f"EN={dom_full['en']['bpb']:.5f} Cos={dom_full['cosmo']['bpb']:.5f} "
        f"Code={dom_full['code']['bpb']:.5f} Wiki={dom_full['wiki']['bpb']:.5f} WkRare={dom_full['wiki']['rare_bpb']:.5f} | "
        f"steady={steady_tok_s/1000:.1f}K tok/s | train={train_s:.0f}s eval={eval_s:.0f}s | VRAM={peak_alloc:.2f}/{peak_resv:.2f}G",
        flush=True,
    )
    if fw_diag:
        print(f"    PostMoE FastWeight learned controls: {fw_diag}", flush=True)

    result = dict(
        name=name,
        params=sum(p.numel() for p in m.parameters()),
        weighted_bpb=mix_bpb,
        rare_bpb=rare_bpb,
        domains=dom_full,
        train=dict(
            tokens=int(schedule.tokens),
            steps=steps,
            seconds=train_s,
            schedule_sha256=schedule.sha256,
            seed=seed,
            settings=dataclasses.asdict(options), micro_b=micro_b, accum=accum,
            steady_tok_s=steady_tok_s, warmup_steps=warmup_steps, probe_seconds=probe_seconds,
            peak_alloc_gib=peak_alloc,
            peak_resv_gib=peak_resv,
            probes=probes,
        ),
        moe_diag=moe_diag,
        fw_diag=fw_diag,
    )
    del update, m, opt
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", "--cache", dest="cache", type=Path, default=arena_cache.cache_root())
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "runs" / "step18_64m")
    ap.add_argument("--mib", type=int, choices=(64, 256), default=64)
    ap.add_argument("--seed", type=int, default=4829)
    ap.add_argument("--micro-b", type=int, default=6)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--fast-rocm", action=argparse.BooleanOptionalAction, default=None,
                    help="Use verified gfx1100 kernels (automatic on the qualified stack).")
    ap.add_argument("--exact-rocm", action="store_true",
                    help="Keep reference reduction order and expert tile geometry for exact comparisons.")
    ap.add_argument("--models", nargs="+", default=["F0", "F1", "F2", "F3", "F4"])
    ap.add_argument("--combo-flags", nargs="*", default=[])
    args = ap.parse_args()

    if args.micro_b < 1 or args.accum < 1:
        ap.error("positive --micro-b and --accum are required")
    if args.exact_rocm and args.fast_rocm is False:
        ap.error("--exact-rocm requires the fast ROCm backend")
    selected = []
    for tok_m in args.models:
        match = next((n for n in NAMES if tok_m in (n, n[:2])), None)
        if not match:
            raise ValueError(f"Unknown model {tok_m}")
        selected.append(match)

    tok, byte_tbl, train_ids, val_ids, bench, rare, meta, digest = load_local_cache(args.cache, args.mib)
    schedule = v7_data.PackedSchedule(train_ids, batch=args.micro_b * args.accum, context=1024, seed=args.seed)
    dev = torch.device("cuda")
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    options = rocm_fast.select_options(args.fast_rocm, args.micro_b, exact=args.exact_rocm)
    print(f"=== Kora v2.5 Local AMD Lab | GPU: {torch.cuda.get_device_name(0)} | mib={args.mib} | B={args.micro_b}x{args.accum} ===", flush=True)
    verify_zero_leakage(selected, dev, tuple(args.combo_flags))

    probe = build_val_probe(val_ids, byte_tbl, max_windows_per_dom=8)
    print(f"Loaded local cache {digest[:16]} | train_mib={args.mib} | tokens={schedule.tokens:,} | steps={schedule.steps}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    res_file = args.out / "results.json"
    all_res = json.loads(res_file.read_text(encoding="utf-8")) if res_file.exists() else {}

    for name in selected:
        if name in all_res:
            print(f"[{name}] already completed in {res_file}, skipping.", flush=True)
            continue
        all_res[name] = train_one(
            name, schedule, probe, val_ids, byte_tbl, rare, dev,
            seed=args.seed, micro_b=args.micro_b, accum=args.accum, combo_flags=tuple(args.combo_flags), options=options,
        )
        # Save compact summary after every model!
        res_file.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    # Compute paired 5,000-draw bootstrap vs F0
    if "F0_KoraV2_Freeze" in all_res:
        f0 = all_res["F0_KoraV2_Freeze"]
        print("\n=== PAIRED 5,000-DRAW BOOTSTRAP vs F0_KoraV2_Freeze (negative = BETTER!) ===", flush=True)
        boots = {}
        for name, r in all_res.items():
            if name == "F0_KoraV2_Freeze":
                continue
            ci = paired_bootstrap_mix(f0["domains"], r["domains"], draws=5000, seed=args.seed)
            boots[f"{name}_minus_F0"] = ci
            d_code = r["domains"]["code"]["bpb"] - f0["domains"]["code"]["bpb"]
            d_wiki = r["domains"]["wiki"]["bpb"] - f0["domains"]["wiki"]["bpb"]
            d_rare = r["rare_bpb"] - f0["rare_bpb"]
            verdict = "WIN!" if ci["ci95"][1] < 0 else ("LOSE" if ci["ci95"][0] > 0 else "TIE")
            print(
                f"  {name:24s} | Mix={ci['delta']:+.5f} [{ci['ci95'][0]:+.5f}, {ci['ci95'][1]:+.5f}] ({verdict:4s}) | "
                f"Code={d_code:+.5f} | Wiki={d_wiki:+.5f} | Rare={d_rare:+.5f}",
                flush=True,
            )
        (args.out / "bootstrap.json").write_text(json.dumps(boots, indent=2), encoding="utf-8")


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except SystemExit as exc:
        rc = int(exc.code or 0)
    except BaseException:
        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
