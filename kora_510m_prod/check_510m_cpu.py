"""Repeatable Kora Stage 0. Tiny real CPU runs and full-size meta tensors only."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[key] = ""
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"
for key in ("TEMP", "TMP", "TMPDIR"):
    os.environ[key] = str(ROOT)

import ast
import copy
import hashlib
import inspect
import json
import math
import random
import re
import struct
import subprocess
import tempfile
import traceback
import warnings
from collections import Counter
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)

import _optim_math as reference
import blackwell_flash_copydoc_ce as flash
import blackwell_triton_ops as ops
from _kernel_cpu import flash_tile_audit, tile_audit
from checkpoint_510m import (Checkpoints, IncompatibleRun, atomic_json, atomic_write, capture_rng,
                             marker, verified_load)
from config_510m import BOS, GLOBAL_TOKENS, IGNORE, MILESTONES, SPECIAL, Config510M, Curriculum, mini_510m
from data_pack_510m import MASK, PackedStream, first_fit_decreasing, sha256_file
from eval_510m import DOMAINS, next_probabilities
from model_510m import DualCopyDoc, Kora510M, commit_load, document_layout
from optim_510m import (BalancedNesterov, DisjointZClip, Optim510M, Schedule, SpikeOnlyZClip,
                        TriSWA, ZCLIP4_CAPS, e5_anchor_hc_projs_, logical_layout, optimizer_census,
                        partition, swa_window_size)
from sigreg_510m import (E2_BETA_HINGE, E2_FLOOR, E2_KNOTS, E2_LAM_MAX, E2_SLICES,
                         AdaFastSIGRegFn, MaskedSIGReg)
from train_510m_blackwell import (Telemetry, TrainingEngine, estimate_budget, seed_everything)

CPU = torch.device("cpu")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def expect(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


def exact(a, b, path="root"):
    """Check recursive state equality including float bit patterns and hidden buffers."""
    require(type(a) is type(b), f"{path} type mismatch")
    if torch.is_tensor(a):
        require(a.dtype == b.dtype and a.shape == b.shape, f"{path} tensor mismatch")
        left = a.detach().contiguous().reshape(-1).view(torch.uint8)
        right = b.detach().contiguous().reshape(-1).view(torch.uint8)
        require(torch.equal(left, right), f"{path} bit mismatch")
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), f"{path} keys")
        for key in a:
            exact(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        require(len(a) == len(b), f"{path} length")
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            exact(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        require(struct.pack("d", a) == struct.pack("d", b), f"{path} float")
    else:
        require(a == b, f"{path} value")


def diff(a, b):
    value = (a.detach().float()-b.detach().float()).abs().max().item()
    require(math.isfinite(value), "Nonfinite tensor discrepancy")
    return value


def fixture(directory, *, seed=9341, shards=4, docs=63, masked=True):
    directory.mkdir(exist_ok=True, parents=True)
    rng = random.Random(seed)
    corpus = []
    for shard in range(shards):
        raw = []
        for j in range(docs):
            length = rng.choice((1, 2, 4, 6, 8, 11, 12, 17, 26, 43, 71))
            doc = [BOS]+[rng.randint(8, 48) for _ in range(length)]+[1]
            if j % 3 == 0:
                doc[0] |= MASK
            if masked and j % 4 == 0:
                doc[1] |= MASK
            corpus.append(doc)
            raw.extend(doc)
        np.asarray(raw, dtype="<u2").tofile(directory/f"shard-{shard}.bin")
    return corpus


def meta_census():
    cfg = Config510M()
    with torch.device("meta"):
        model = Kora510M(cfg)
        result = model.census()
        physical = sum(p.numel() for p in model.parameters())
        active = physical
        for i, block in enumerate(model.layers):
            if i < 2:
                require(block.up.weight.shape == (3168, 768) and block.experts is None, "Dense FFN")
            else:
                e = block.experts
                require(block.up.weight.shape == (1440, 768) and e.up.shape == (24, 864, 768)
                        and e.down.shape == (24, 768, 864), "Routed FFN")
                active -= e.up[2:].numel()+e.down[2:].numel()
        trunk = torch.empty(2, 14, 4, 4096, 64, dtype=torch.bfloat16)
        pointer = torch.empty(2, 2, 4096, 32, dtype=torch.bfloat16)
        cache = cfg.kv_bytes()
        require((physical, active) == (510_419_501, 160_064_045), "Parameter drift")
        require(result["inactive"] == 350_355_456, "Inactive expert count")
        require(cache["total"] == trunk.nbytes+pointer.nbytes == 59_768_832, "KV bytes")
        require(all(p.is_meta for p in model.parameters()), "Full-size materialization")
        with_mtp = Kora510M(replace(cfg, enable_mtp=True, sigreg="both"))
        extra = with_mtp.census()
        historical = Kora510M(replace(cfg, enable_mtp=True, tri=131072)).census()
        require((historical["stored"], historical["active"]) == (509_653_421, 159_297_965),
                "Historical ReLU-squared MTP layout")
        require(extra["stored"]-physical == 7_622_528 and extra["active"]-active == 7_622_528,
                "Draft parameter budget")
        require(with_mtp.c.kv_bytes()["total"] == 63_963_136, "MTP KV")
        meta = model.export_metadata()
        require(meta["tap_ids"] == (0, 3, 6, 9, 12) and meta["special_ids"]["<|bos|>"] == 0,
                "KORA2 metadata")
        require(meta["architecture"] == "kora-v2.7plus-relu2" and "v30_dynamics" not in meta["config"],
                "KORA2 schema drift")
        legacy = Kora510M(Config510M(v30_dynamics=False))
        require(legacy.export_metadata() == meta, "v3.0 changed KORA2 metadata")
        require(set(model.state_dict()) == set(legacy.state_dict()), "v3.0 changed state_dict keys")
        require(set(model.export_weights()) == set(legacy.export_weights()), "v3.0 changed export_weights keys")
        require(len(model.memory.tables) == 2 and model.memory.tables[0].weight.shape == (1048576, 16),
                "Eight-head N2 layout")
        require(meta["tied_output"] in model.export_weights(), "Tied export")
        batches = ops._plan(partition(model)["muon"])
        batches_legacy = ops._plan(partition(legacy)["muon"])
    return dict(**result, kv_bf16_bytes_4k=cache, moe=dict(layers=list(cfg.sites), experts=24,
                width=864, top_k=2, dense=3168, shared=1440), head_width=64, gqa=[12, 4],
                draft_stored=extra["stored"], draft_active=extra["active"],
                draft_kv_bytes_4k=with_mtp.c.kv_bytes()["total"], polar_batches=len(batches),
                legacy_polar_batches=len(batches_legacy), v30_state_dict_parity=True,
                historical_mtp_counts=[historical["stored"], historical["active"]])


def bijection():
    with torch.device("meta"):
        for v30 in (True, False):
            model = Kora510M(Config510M(v30_dynamics=v30))
            rep = optimizer_census(model)
            require(rep["trainable"] == 510_419_501, "Meta ownership total")
            require(rep["parts"]["muon"]["parameters"] == 442_613_760, "NorMuon census")
            require(rep["parts"]["sinkhorn"]["parameters"] == 58_720_256, "Sinkhorn census")
            groups = partition(model)
            for g in groups["muon"]:
                for p in g["params"]:
                    phys = tuple(p.shape[-2:])
                    split = g.get("split") or ((p.numel() // (phys[0] * phys[1]), *phys),)
                    for _, r, s in split:
                        require(min(r, s) >= 32 and min(r, s) % 32 == 0, f"Unaligned slice {(r, s)}")
            if v30:
                report = rep
                pv = model.pointer.v.weight
                pv_groups = [g for g in groups["muon"] if any(p is pv for p in g["params"])]
                require(len(pv_groups) == 1 and pv_groups[0]["split"] == ((2, 32, 768),)
                        and pv_groups[0]["weight_decay"] == 0.01, "E3 510M pointer.v split")
                kv0 = model.layers[0].kv.weight
                kv_groups = [g for g in groups["muon"] if any(p is kv0 for p in g["params"])]
                require(len(kv_groups) == 1 and kv_groups[0]["split"] == ((2, 256, 768),),
                        "E5 510M kv split")
                q0 = model.layers[0].q.weight
                q_groups = [g for g in groups["muon"] if any(p is q0 for p in g["params"])]
                require(len(q_groups) == 1 and q_groups[0]["split"] == ((12, 64, 768),),
                        "E5 510M q split")
    for v30 in (True, False):
        tag = "v30" if v30 else "v27"
        for mode in ("base", "joint", "frozen"):
            m = Kora510M(mini_510m(enable_mtp=mode != "base", v30_dynamics=v30,
                                   sigreg="off" if mode == "frozen" else "auto"))
            if mode == "frozen":
                m.freeze_for_mtp()
            opt = Optim510M(m, Schedule(4, 64, v30_dynamics=v30))
            expected = Counter(id(p) for p in m.parameters() if p.requires_grad)
            actual = Counter(id(p) for g in opt.param_groups for p in g["params"])
            clipped = Counter(id(p) for clip in opt.clippers.values() for p in clip.params)
            if v30:
                muon_ids = Counter(id(p) for p in opt.muon_params)
                require(expected == actual and max(actual.values()) == 1, "v30 parameter ownership")
                require(not (set(clipped) & set(muon_ids)), "ZClip4 must exclude NorMuon params")
                require(clipped + muon_ids == expected, "ZClip4 + NorMuon must partition all trainable params")
                if mode != "frozen":
                    require(tuple(opt.clippers.keys()) == tuple(k for k, _ in ZCLIP4_CAPS), "ZClip4 bucket names")
                    require(all(len(opt.clip_groups[k]) > 0 for k, _ in ZCLIP4_CAPS), "Empty ZClip4 bucket")
            else:
                require(expected == actual == clipped and max(actual.values()) == 1, "v27 parameter ownership")
            if mode != "frozen":
                owners = {name: group for group, names in opt.layout for name in names}
                for name, group in (("emb.weight", "tied_vocab"), ("memory.tables.1.weight", "static_engram"),
                                    ("depth.2.query", "control_vec"), ("semantic.1.gate.bias", "control"),
                                    ("layers.0.canon.1.weight", "canon"), ("pointer.q.weight", "muon"),
                                    ("pointer.v.weight", "muon"),
                                    ("pointer.head_ctrl.bias", "control_scalar"), ("pointer.w_sharp", "control_scalar"),
                                    ("pointer.u_cmp", "control_scalar"), ("pointer.self_bias_1", "control_scalar"),
                                    ("backout_lam", "control_scalar"), ("backout_beta", "control_scalar"),
                                    ("memory.gates.0.bias", "control_scalar")):
                    require(owners[name] == group, f"Wrong owner for {name}: got {owners.get(name)}")
                named = dict(m.named_parameters())
                if v30:
                    require(id(named["emb.weight"]) in {id(p) for p in opt.clip_groups["vocab"]}, "vocab bucket")
                    ptr_ids = {id(p) for p in opt.clip_groups["ptr_vec"]}
                    hc_ids = {id(p) for p in opt.clip_groups["hc_route"]}
                    ta_ids = {id(p) for p in opt.clip_groups["trunk_adam"]}
                    for nm in ("layers.0.canon.0.weight", "depth.2.query", "pointer.gate.weight", "pointer.w_sharp"):
                        require(id(named[nm]) in ptr_ids, f"{nm} must be in ptr_vec")
                    for nm in ("layers.0.hc.0.proj.weight", "backout_lam", "memory.gates.0.bias", "semantic.1.gate.bias"):
                        require(id(named[nm]) in hc_ids, f"{nm} must be in hc_route")
                    for nm in ("memory.tables.0.weight", "bank.values.weight", "bank.k1", "final.weight"):
                        require(id(named[nm]) in ta_ids, f"{nm} must be in trunk_adam")
                else:
                    control_ids = {id(p) for p in opt.clip_groups["control"]}
                    trunk_ids = {id(p) for p in opt.clip_groups["trunk"]}
                    for name in ("pointer.head_ctrl.bias", "pointer.w_sharp", "pointer.u_cmp",
                                 "pointer.self_bias_1", "backout_lam", "backout_beta",
                                 "memory.gates.0.bias", "memory.gates.1.bias"):
                        p = named[name]
                        require(id(p) in control_ids and id(p) not in trunk_ids,
                                f"{name} must be clipped in control (0.55), not trunk (0.85)")
            report[f"{tag}_{mode}_mini_tensors"] = len(actual)
    return report


def schedules():
    n = 343_000
    plan = Curriculum(n)
    phases = list(plan.phases())
    require([p["steps"] for p in phases] == [171500, 102900, 68600], "Context shares")
    require([p["batch"] for p in phases] == [128, 64, 32], "Global row counts")
    variants = []
    for v30 in (True, False):
        swa = TriSWA(n, scale_safe=v30)
        if v30:
            require(swa.window == 4096 and len(swa.indices) == 16, "E5 scale-safe SWA window")
        else:
            require(swa.window <= 128 and len(swa.indices) <= 16 and max(swa.lags.values()) < 43,
                    "Legacy D3 SWA horizon")
        swa_set = set(swa.indices)
        for floor in (.020, .045):
            schedule = Schedule(n, floor=floor, v30_dynamics=v30)
            previous_factor, previous_taper, previous_remaining = 0., 0., 1.
            previous_bias = schedule.bias_base
            previous_e2 = 0.
            previous_control = [8., 4., 10.]
            previous_lr = [0.]*3
            transitions = []
            for step in range(1, n+1):
                rates = schedule.at(step)
                f = rates.factor
                require(math.isfinite(f) and 0 < f <= 1, "Nonfinite or out-of-range WSD")
                require(f >= previous_factor if step <= schedule.warm_steps else f <= previous_factor,
                        "Non-monotone WSD")
                require(0 <= rates.remaining <= previous_remaining, "Annealing regression")
                require(previous_taper <= rates.taper <= 1, "D2 regression")
                if v30:
                    p = step / n
                    if p < 0.05:
                        require(rates.e2_lambda == 0.0, "E2 delay violation")
                    elif p < 0.15:
                        require(previous_e2 <= rates.e2_lambda <= E2_LAM_MAX + 1e-12, "E2 ramp non-monotone")
                    elif step <= schedule.stable_end:
                        require(abs(rates.e2_lambda - E2_LAM_MAX) < 1e-12, "E2 plateau drift")
                    else:
                        require(0.0 <= rates.e2_lambda <= previous_e2 + 1e-12, "E2 tail anneal non-monotone")
                    require(abs(rates.e2_lambda - previous_e2) < 1e-5, "E2 lambda discontinuity")
                else:
                    require(rates.e2_lambda == 0.0, "Legacy v2.7 must have zero e2_lambda")
                # Warmup bias rate must NEVER decay (guards against Wave 10 J2 warmup collapse).
                if step <= schedule.warm_steps:
                    require(rates.bias_rate == schedule.bias_base and rates.taper == 0.,
                            "Warmup decayed load-bias rate or D2 control taper")
                elif step <= schedule.stable_end:
                    require(rates.bias_rate == schedule.bias_base, "Stable load-bias rate drifted")
                else:
                    require(0. <= rates.bias_rate <= previous_bias, "Non-monotone Stage C bias decay")
                if step in swa_set:
                    require(rates.bias_rate == 0., "Load-bias rate must be frozen across Tri-SWA window")
                for j, (name, base, low) in enumerate((("control", 8., 1.5), ("control_vec", 4., 1.5),
                                                        ("canon", 10., 2.5))):
                    mult = rates.multiplier(name, base)
                    require(low <= mult <= previous_control[j], "D2 bound")
                    if step > schedule.warm_steps:
                        require(f*mult <= previous_lr[j], "D2 learning-rate spike")
                    previous_control[j], previous_lr[j] = mult, mult*f
                if step in (171501, 274401, 291551):
                    require(f <= previous_factor and previous_factor-f < 1e-8, "Boundary jump")
                    transitions.append(dict(step=step, context=plan.context(step), delta=f-previous_factor))
                previous_factor, previous_taper, previous_remaining = f, rates.taper, rates.remaining
                previous_bias = rates.bias_rate
                previous_e2 = rates.e2_lambda
            require(f == floor and previous_control == [1.5, 1.5, 2.5], "Final WSD/D2")
            if v30:
                require(previous_e2 == 0.0, "Final E2 lambda must anneal to 0")
            require(schedule.at(schedule.stable_end).taper == 1. and schedule.at(schedule.stable_end - 1).taper < 1.,
                    "D2 control taper must settle at WSD Stage C start (stable_end)")
            require(schedule.stable_end == 291550 and schedule.warm_steps == 10290, "WSD phase sizes")
            require(schedule.bias_base < 0.006 and schedule.at(n).bias_rate == 0., "45B bias rate bounds")
            variants.append(dict(v30_dynamics=v30, floor=floor, transitions=transitions, finite=True,
                                 lr_spikes=0, bias_base=round(schedule.bias_base, 6),
                                 bias_freeze_start=schedule.bias_freeze_start,
                                 swa_window=swa.window, swa_lags=swa.lags))
    swa_v30 = TriSWA(n, scale_safe=True)
    return dict(simulated_steps=n, phases=phases, variants=variants, warmup_steps=10290,
                decay_steps=51450, d2_settled_at=291550, bias_frozen_in_swa=True,
                swa_window_v30=swa_v30.window, swa_lags_v30=swa_v30.lags,
                snapshots=len(swa_v30.indices))



def packing(root):
    rng = random.Random(528)
    for _ in range(100):
        lengths = [rng.randint(1, 200) for _ in range(50)]
        context = rng.choice([8, 16, 32, 63])
        segments = [(j, 0, size) for j, size in enumerate(lengths)]
        oracle = []
        for segment in sorted(segments, key=lambda x: -x[-1]):
            size = segment[-1]
            for items, free in oracle:
                if free[0] >= size:
                    items.append(segment)
                    free[0] -= size
                    break
            else:
                oracle.append(([segment], [-size % context]))
        require(first_fit_decreasing(segments, context) == [(a, b[0]) for a, b in oracle], "FFD order")
    path = root/"packing"
    corpus = fixture(path, masked=False)
    expected = Counter((a & (MASK-1), b) for doc in corpus for a, b in zip(doc, doc[1:]))
    seen = Counter()
    stream = PackedStream(path, seed=52, window_docs=9, vocab=128)
    restored = None
    target = sum(expected.values())
    checks = 0
    try:
        while target-stream.token_count:
            left = target-stream.token_count
            t = min(left, rng.choice([8, 16, 32, 64]))
            if left-t == 1:
                t += 1
            if stream.token_count > 100 and restored is None:
                restored = PackedStream(path, seed=0, window_docs=9, vocab=128)
                restored.load_state_dict(stream.state_dict())
            x, y = stream.next_batch(1, t)
            require(not (y <= 0).any(), "Padding, BOS target or omitted label")
            require(bool(((x[:, 1:] == BOS) | (x[:, 1:] == y[:, :-1])).all()), "Cross-document target")
            seen.update(zip(x.flatten().tolist(), y.flatten().tolist()))
            if restored is not None:
                exact((x, y), restored.next_batch(1, t))
                checks += 1
        require(seen == expected and stream.token_count == target and not stream.available,
                "Document pairs lost or repeated")
        before = stream.state_dict()
        expect(StopIteration, stream.next_batch, 1, 2)
        exact(before, stream.state_dict())
        # Read a prefix and alter the corpus without changing its size.
        changed = PackedStream(path, vocab=128, window_docs=9)
        changed.next_batch(1, 8)
        checkpoint = changed.state_dict()
        changed.source.close()
    finally:
        stream.source.close()
        if restored is not None:
            restored.source.close()
    first = path/"shard-0.bin"
    with first.open("r+b") as f:
        f.seek(2)
        f.write(struct.pack("<H", 101))
    mutated = PackedStream(path, vocab=128, window_docs=9)
    try:
        expect(ValueError, mutated.load_state_dict, checkpoint)
    finally:
        mutated.source.close()
    return dict(pairs=target, repeated=0, skipped=0, padded=0, shards=4, ffd_oracles=100,
                exact_resumed_rows=checks, finite_eof_rollback=True, changed_shard_rejected=True)


def isolation(root):
    seed_everything(129, CPU)
    model = Kora510M(mini_510m(enable_mtp=True, sigreg="both")).eval()
    with torch.no_grad():
        # Nonzero causal taps, backout and recency controls rule out vacuous passes.
        for layer in model.layers:
            for conv in layer.canon:
                conv.weight[1:].normal_(0., .18)
        model.pointer.u_cmp.normal_(0., .2)
        model.pointer.w_sharp.normal_(0., .15)
        model.pointer.head_ctrl.weight.normal_(0., .05)
        model.backout_lam.normal_(0., .2)

    def outputs(x, y):
        h, info = model.features(x, taps=True)
        ptr = model.pointer(h, x, info["prev2"], info["prev"], info["docs"], y)
        ce = model.ce(h, model.emb.weight, y, ptr)
        require(not ptr["lam"][x == 0].any(), "Nonzero BOS copy gate")
        return (h, info["taps"], info["draft_hidden"], ce["mix"], ce["base"], ptr["target_mass"],
                ptr["gate_logit"], ptr["lam"], ptr["pi0"], ptr["lift"])

    @torch.no_grad()
    def compare(x, y, cut, past):
        changed = x.clone()
        alter = slice(None, cut) if past else slice(cut, None)
        protected = slice(cut, None) if past else slice(None, cut)
        changed[:, alter] = (changed[:, alter]+49) % 120 + 1
        ref = outputs(x, y)
        other = outputs(changed, y)
        require(diff(ref[0][:, alter], other[0][:, alter]) > 1e-4, "Weak leak perturbation")
        error = max(diff(a[:, protected], b[:, protected]) for a, b in zip(ref, other, strict=True))
        require(error == 0., f"Isolation error {error}")
        return error

    for length in (16, 63, 64, 65, 77, 128):
        x = torch.randint(8, 16, (2, length))
        x[:, [0, 1, length//3, 2*length//3]] = BOS
        y = torch.randint(8, 16, x.shape)
        compare(x, y, length//3, True)
        compare(x, y, length//2, False)
    packed = root/"isolation"
    packed.mkdir()
    raw = [v for i in range(16) for v in [0, 9, 8, 10+i, 9, 8, 10+i, 11, 1]]
    np.array(raw, dtype="<u2").tofile(packed/"packed.bin")
    stream = PackedStream(packed, vocab=128)
    x, y = stream.next_batch(2, 64)
    stream.source.close()
    require(bool((x[:, ::8] == 0).all()), "Expected eight documents per row")
    cross = compare(x, y, 24, True)
    future = compare(x, y, 29, False)

    # Per-position differentiable loss. No gradient may reach a previous document or future input.
    observed = []

    def hook(_, __, value):
        observed.append(value)

    handle = model.emb.register_forward_hook(hook)
    try:
        h, info = model.features(x)
        ptr = model.pointer(h, x, info["prev2"], info["prev"], info["docs"], y)
        mix, _ = model.ce.likelihood(h, model.emb.weight, y, ptr)
        objective = mix[:, 28].sum()+info["draft_hidden"][:, 28, 1].sum()
        gradient = torch.autograd.grad(objective, observed[0])[0]
    finally:
        handle.remove()
    earlier = gradient[:, :24].abs().max().item()
    later = gradient[:, 29:].abs().max().item()
    require(earlier == later == 0. and gradient[:, 24:29].abs().max() > 0., "Gradient boundary leak")
    return dict(future_max_abs=future, cross_bos_max_abs=cross, earlier_gradient_max_abs=earlier,
                future_gradient_max_abs=later, packed_docs_per_row=8, nonidentity_canon=True,
                protected_outputs=10, tile_edges=[63, 64, 65])


def build_engine(path, *, seed=4829, joint=True, total_steps=4, accelerated=False, v30_dynamics=True):
    seed_everything(seed, CPU)
    sigreg = ("e2_depth" if joint else "e2") if v30_dynamics else ("both" if joint else "off")
    cfg = mini_510m(enable_mtp=joint, sigreg=sigreg, v30_dynamics=v30_dynamics,
                    checkpoint_blocks=joint)
    model = Kora510M(cfg)
    stream = PackedStream(path, seed=seed, vocab=128, window_docs=11)
    opt = Optim510M(model, Schedule(total_steps, 64, v30_dynamics=v30_dynamics),
                    consolidated=accelerated)
    return TrainingEngine(model, opt, stream, Curriculum(total_steps, 64, (8, 16, 32)), 2)


def bit_exact_resume(root, *, joint, accelerated=False, v30_dynamics=True):
    path = root/f"resume-{int(joint)}-{int(accelerated)}-{int(v30_dynamics)}"
    fixture(path, seed=346, masked=True)
    full = build_engine(path, joint=joint, accelerated=accelerated, v30_dynamics=v30_dynamics)
    trajectory = [full.step() for _ in range(4)]
    states = copy.deepcopy(full.model.state_dict())
    optimizer = copy.deepcopy(full.opt.state_dict())
    reader_ema = full.model.reader_gate_ema.detach().clone()
    rng = capture_rng(CPU)
    following = full.stream.next_batch(2, 32)
    full.stream.source.close()
    short = build_engine(path, joint=joint, accelerated=accelerated, v30_dynamics=v30_dynamics)
    prefix = [short.step() for _ in range(2)]
    store = Checkpoints(path/"snapshots")
    contract = dict(joint=joint, seed=4829, v30_dynamics=v30_dynamics)
    saved = store.save(short.model, short.opt, short.stream, contract)
    require(sha256_file(saved) in saved.name, "Checkpoint digest missing")
    short.stream.source.close()
    del short
    # Cross-mode restore must fail loudly.
    wrong = build_engine(path, seed=981, joint=joint, accelerated=accelerated, v30_dynamics=not v30_dynamics)
    expect(IncompatibleRun, store.restore, wrong.model, wrong.opt, wrong.stream,
           dict(joint=joint, seed=4829, v30_dynamics=not v30_dynamics))
    wrong.stream.source.close()
    del wrong
    fresh = build_engine(path, seed=981, joint=joint, accelerated=accelerated, v30_dynamics=v30_dynamics)
    # Force all generators away from the original trajectory.
    random.random()
    np.random.uniform()
    torch.randn(197)
    recovered = store.restore(fresh.model, fresh.opt, fresh.stream, contract)
    require(recovered["tokens"] == 128 and recovered["step"] == 2, "Wrong recovery boundary")
    resumed = prefix + [fresh.step() for _ in range(2)]
    after = fresh.stream.next_batch(2, 32)
    fresh.stream.source.close()
    exact(following, after)
    exact(states, fresh.model.state_dict(), "weights")
    exact(optimizer, fresh.opt.state_dict(), "optimizer")
    exact(reader_ema, fresh.model.reader_gate_ema, "reader_gate_ema")
    exact(rng, capture_rng(CPU), "rng")
    for left, right in zip(trajectory, resumed, strict=True):
        exact(left.metrics, right.metrics, "training metrics")
        exact(left.norms, right.norms, "gradient norms")
        exact(left.counts, right.counts, "MoE loads")
    maximum = max(diff(states[n], p) for n, p in fresh.model.named_parameters())
    ema_diff = diff(reader_ema, fresh.model.reader_gate_ema)
    a, b = trajectory[-1].metrics[0].item(), resumed[-1].metrics[0].item()
    require(a == b and maximum == 0. and ema_diff == 0., "Resume drift")
    if v30_dynamics:
        require(diff(reader_ema, torch.full_like(reader_ema, 0.015)) > 0.,
                "E2 reader_gate_ema must update during v3.0 training")
    return dict(full_step4_loss=a, resumed_step4_loss=b, step4_loss_delta=abs(a-b),
                step4_loss_fp32_hex=struct.pack(">f", a).hex(), max_weight_diff=maximum,
                reader_gate_ema_diff=ema_diff,
                next_batch_max_diff=max(diff(a, b) for a, b in zip(following, after, strict=True)),
                next_batch_sha256=hashlib.sha256(torch.stack(after).numpy().tobytes()).hexdigest(),
                all_optimizer_states_bit_exact=True, all_model_buffers_bit_exact=True, rng_bit_exact=True,
                contexts=[r.context for r in trajectory], valid_targets=[r.valid for r in trajectory],
                swa_observations=fresh.opt.swa.count, dtype="float32", joint_mtp=joint,
                v30_dynamics=v30_dynamics, sigreg=fresh.model.c.sigreg, consolidated=accelerated)



def recovery(root):
    path = root/"recovery"
    fixture(path, seed=121)
    engine = build_engine(path, joint=False, total_steps=7)
    store = Checkpoints(path/"ckpt", keep=2, milestones=(100,))
    expected = None
    for step in range(1, 6):
        engine.step()
        if step == 4:
            expected = copy.deepcopy(engine.model.state_dict())
        latest = store.save(engine.model, engine.opt, engine.stream, {"trial": 1})
    files = store.candidates()
    require(len(files) == 3 and sum("m100" in p.name for p in files) == 1, "Rotation or milestone")
    require(all(marker(math.ceil(t/GLOBAL_TOKENS)*GLOBAL_TOKENS, GLOBAL_TOKENS) == f"m{t}"
                for t in MILESTONES), "Budget milestone rounding")
    # Change one byte without changing file length or metadata.
    with latest.open("r+b") as f:
        f.seek(203)
        byte = f.read(1)[0]
        f.seek(203)
        f.write(bytes([byte ^ 1]))
    expect(ValueError, verified_load, latest)
    (store.directory/"interrupted.tmp").write_bytes(b"unfinished")
    with warnings.catch_warnings(record=True) as rejects:
        restored = store.restore(engine.model, engine.opt, engine.stream, {"trial": 1})
        require(len(rejects) == 1 and restored["step"] == 4, "Automatic fallback failed")
    exact(expected, engine.model.state_dict())
    expect(IncompatibleRun, store.restore, engine.model, engine.opt, engine.stream, {"trial": 2}, str(files[1]))
    for p in files:
        p.write_bytes(b"truncated")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expect(RuntimeError, store.restore, engine.model, engine.opt, engine.stream, {"trial": 1})
    engine.stream.source.close()
    previous = path/"stable.bin"
    previous.write_bytes(b"stable")

    def fail(writer):
        writer.write(b"incomplete")
        raise OSError("Simulated interruption")

    expect(OSError, atomic_write, previous, fail)
    require(previous.read_bytes() == b"stable" and not list(path.glob("*.tmp")), "Interrupted rename")
    telemetry = path/"log.jsonl"
    telemetry.write_bytes(b'{"step": 1}\n{"ste')
    Telemetry(telemetry)
    require(telemetry.read_bytes() == b'{"step": 1}\n', "Interrupted JSONL")
    return dict(last_k=2, milestones=list(MILESTONES), retained_milestone=True,
                rejected_corrupt_step=5, recovered_step=4, all_invalid_fails_closed=True,
                tmp_ignored=True, interrupted_write_preserved=True, telemetry_repaired=True)


def optimizer_math():
    seed_everything(371, CPU)
    p = torch.nn.Parameter(torch.randn(32, 8))
    table = torch.nn.Parameter(torch.randn(21, 8))
    opt = BalancedNesterov([dict(group="tied_vocab", params=[p], lr=.001),
                            dict(group="static_engram", params=[table], lr=.005)])
    old, old_table = p.detach().clone(), table.detach().clone()
    p.grad, table.grad = torch.randn_like(p), torch.randn_like(table)
    table.grad[::2] = 0.
    beta = .95
    norm = p.grad.norm(dim=-1, keepdim=True)
    grad = p.grad*norm/(norm+.25*norm.mean())
    estimate = old - .00098*reference.balance_direction(grad.lerp((1-beta)*grad, beta))
    estimate -= estimate.mean(0)-old.mean(0)
    estimate -= .000098*old.mean(0)
    expected_table = old_table - .0049*reference.balance_direction(table.grad.lerp(.05*table.grad, beta))
    opt.step()
    d1 = max(diff(p, estimate), diff(table, expected_table))
    require(d1 < 5e-7 and torch.equal(table[::2], old_table[::2]), "D1 correction or sparse rows")
    worst = 0.
    for v30 in (False, True):
        c = mini_510m(v30_dynamics=v30)
        raw = Kora510M(c)
        consolidated = copy.deepcopy(raw)
        base = Optim510M(raw, Schedule(25, 64, v30_dynamics=v30))
        fast = Optim510M(consolidated, Schedule(25, 64, v30_dynamics=v30), consolidated=True)
        base.prepare(1)
        fast.prepare(1)
        for _ in range(3):
            for t, u in zip(raw.parameters(), consolidated.parameters(), strict=True):
                grad = torch.randn_like(t)*.04
                t.grad, u.grad = grad, grad.clone()
            base.parts["muon"].step()
            fast.parts["muon"].step()
            worst = max(worst, *(diff(x, y) for x, y in zip(raw.parameters(), consolidated.parameters(), strict=True)))
    require(worst < 1e-5, "Consolidated NorMuon parity")
    untouched = copy.deepcopy(base.state_dict())
    before = copy.deepcopy(raw.state_dict())
    next(raw.parameters()).grad.fill_(float("nan"))
    expect(FloatingPointError, base.step, base.schedule.at(1), torch.tensor(1.), None, None)
    exact(before, raw.state_dict())
    exact(untouched, base.state_dict())

    t = torch.nn.Parameter(torch.zeros(5))
    clip = DisjointZClip([t], .85, CPU)
    for _ in range(24):
        t.grad = torch.full((5,), .01)
        clip.apply(clip.norm())
    t.grad = torch.full((5,), 50.)
    clip.apply(clip.norm())
    require(float(t.grad.norm()) < .03 and int(clip.fires) == 1, "Winsorized spike")
    return dict(d1_max_abs=d1, static_inactive_rows_unchanged=True, normuon_max_abs=worst,
                nonfinite_rejected_before_update=True, spike_fires=int(clip.fires),
                post_clip_norm=float(t.grad.norm()))


def e2_adasemreg():
    seed_everything(302, CPU)
    g, n, d, m = 24, 96, 32, E2_SLICES
    sr = MaskedSIGReg(knots=E2_KNOTS, t_max=3.0)
    x0 = F.normalize(torch.randn(g, n, d), dim=-1) * math.sqrt(float(d))
    mask = (torch.rand(n) > 0.1).float()
    gen = torch.Generator().manual_seed(777)
    basis = F.normalize(torch.randn(g, d, m, generator=gen), p=2, dim=1)
    w_r = torch.tensor([0.20, 1.00, 1.50])
    gw = ((w_r / w_r.sum()) / 8.0).repeat_interleave(8)

    x_fast = x0.clone().requires_grad_(True)
    loss_fast, pg_fast = AdaFastSIGRegFn.apply(
        x_fast, mask, basis, sr.t, sr.target, sr.wt, gw, E2_FLOOR, E2_BETA_HINGE, 32
    )
    dx_fast = torch.autograd.grad(loss_fast, x_fast)[0]

    x_ref = x0.clone().requires_grad_(True)
    proj = torch.bmm(x_ref.float(), basis)
    th = sr.t.view(1, -1, 1, 1) * proj.unsqueeze(1)
    mc = mask.view(1, 1, n, 1)
    denom = mask.sum().clamp_min(1.0)
    dr = (th.cos() * mc).sum(dim=2) / denom - sr.target.view(1, -1, 1)
    di = (th.sin() * mc).sum(dim=2) / denom
    per_g = ((dr.square() + di.square()) * sr.wt.view(1, -1, 1)).sum(dim=1).mean(dim=1)
    phi = E2_BETA_HINGE * F.softplus((per_g - E2_FLOOR) / E2_BETA_HINGE)
    loss_ref = (phi * gw).sum()
    dx_ref = torch.autograd.grad(loss_ref, x_ref)[0]

    loss_err = diff(loss_fast, loss_ref)
    pg_err = diff(pg_fast, per_g)
    grad_err = diff(dx_fast, dx_ref)
    require(loss_err < 1e-6 and pg_err < 1e-6 and grad_err < 1e-5, "AdaFastSIGRegFn parity")

    # Model integration: reader weighting [0.20, 1.50], trunk detachment, gentler b1/b2, eval parity.
    model = Kora510M(mini_510m(v30_dynamics=True, sigreg="e2"))
    legacy = Kora510M(mini_510m(v30_dynamics=False, sigreg="off"))
    legacy.load_state_dict(model.state_dict())
    x = torch.randint(8, 29, (2, 31))
    x[:, [0, 7, 15]] = 0
    y = x.roll(-1, 1)
    with torch.no_grad():
        exact(model.eval()(x, y)[1]["mix"], legacy.eval()(x, y)[1]["mix"])
    model.train()
    with torch.no_grad():
        model.reader_gate_ema.copy_(torch.tensor([0.001, 0.015, 0.100]))
    weights = model.e2_group_weights()
    require(abs(float(weights.sum()) - 1.0) < 1e-6, "E2 group weights must sum to 1")
    w_per_reader = weights.view(len(model.c.readers), -1).sum(-1)
    require(float(w_per_reader[0]) < float(w_per_reader[1]) < float(w_per_reader[2]),
            "Active-gate reader weighting ordering")
    _, info = model(x, y)
    aux = info["sigreg"]
    require(float(aux.detach()) > 0.0, "E2 SIGReg loss must be positive")
    qgrad, egrad = torch.autograd.grad(aux, (model.semantic["1"].query.weight, model.emb.weight),
                                       allow_unused=True)
    require(qgrad is not None and float(qgrad.norm()) > 0. and egrad is None,
            "E2 must update semantic query only and detach trunk")

    # Gentler b1/b2 bias commit (0.012/0.025 when b_std < 0.8) and exact freeze at rate=0.
    counts = torch.tensor([[10., 0., 0., 0., 0., 0., 0., 0.],
                           [0., 10., 0., 0., 0., 0., 0., 0.]])
    b_low = torch.zeros(2, 8)
    e_low = torch.zeros(2, 8)
    b_ref = torch.zeros(2, 8)
    e_ref = torch.zeros(2, 8)
    commit_load(counts, b_low, e_low, rate=0.025, gentle_floor=True)
    commit_load(counts, b_ref, e_ref, rate=0.025, gentle_floor=False)
    ratio = float(b_low.abs().max() / b_ref.abs().max().clamp_min(1e-8))
    require(abs(ratio - (0.012 / 0.025)) < 1e-5, f"Gentle b1/b2 ratio mismatch: {ratio}")
    b_hi = torch.linspace(-2.0, 2.0, 8).expand(2, 8).clone()
    b_hi_ref = b_hi.clone()
    e_hi, e_hi_ref = torch.zeros(2, 8), torch.zeros(2, 8)
    commit_load(counts, b_hi, e_hi, rate=0.025, gentle_floor=True)
    commit_load(counts, b_hi_ref, e_hi_ref, rate=0.025, gentle_floor=False)
    require(diff(b_hi, b_hi_ref) < 1e-6, "High-std bias must use full rate")
    b_frozen = b_low.clone()
    commit_load(counts, b_frozen, e_low.clone(), rate=0.0, gentle_floor=True)
    exact(b_low, b_frozen, "frozen bias")
    return dict(loss_diff=loss_err, per_g_diff=pg_err, grad_diff=grad_err,
                gentle_ratio=round(ratio, 6), eval_bit_exact=True, frozen_at_zero_rate=True)


def e3_headmuon_zclip4():
    seed_everything(303, CPU)
    # 1. SpikeOnlyZClip formula verification: warmup 1.35*cap, active min(max(cap, mu+2*sigma), 1.35*cap).
    t = torch.nn.Parameter(torch.zeros(4))
    cap = 0.65
    clip = SpikeOnlyZClip([t], cap, CPU)
    # Warmup steps 1..19: allow norms up to 1.35*cap without clipping.
    for _ in range(19):
        t.grad = torch.full((4,), 0.40)  # norm = 0.80 in (cap=0.65, hard=0.8775)
        clip.apply(clip.norm())
    require(int(clip.fires) == 0, "SpikeOnlyZClip must not fire below 1.35*cap during warmup")
    # Warmup spike above 1.35*cap clips to 1.35*cap.
    t_warm = torch.nn.Parameter(torch.zeros(4))
    c_warm = SpikeOnlyZClip([t_warm], cap, CPU)
    t_warm.grad = torch.full((4,), 2.0)  # norm = 4.0 > 1.35*0.65
    c_warm.apply(c_warm.norm())
    require(abs(float(t_warm.grad.norm()) - 1.35 * cap) < 1e-5 and int(c_warm.fires) == 1,
            "Warmup hard cap failed")
    # Active step 20+: quiet regime (mu=0.80, sigma~0 -> max(cap, mu+2*sigma) = 0.80 < 1.35*cap=0.8775).
    t.grad = torch.full((4,), 5.0)  # norm = 10.0 spike
    expected_ceil = min(max(cap, float(clip.mu) + 2.0 * math.sqrt(max(1e-12, float(clip.m2)))), 1.35 * cap)
    clip.apply(clip.norm())
    got_norm = float(t.grad.norm())
    require(abs(got_norm - expected_ceil) < 1e-5 and int(clip.fires) == 1,
            f"Active ZClip4 ceiling mismatch: got {got_norm} vs {expected_ceil}")
    # State round-trip
    saved_state = {k: v.clone() for k, v in clip.state_dict().items()}
    clip2 = SpikeOnlyZClip([t], cap, CPU)
    clip2.load_state_dict(saved_state)
    exact(clip.state_dict(), clip2.state_dict(), "zclip4_state")

    # 2. pointer.v HeadMuon (2, 32, d) wd=0.01 parity (Reference vs Consolidated) & distinction from v2.7.
    m_v30 = Kora510M(mini_510m(v30_dynamics=True))
    m_cons = copy.deepcopy(m_v30)
    m_v27 = Kora510M(mini_510m(v30_dynamics=False))
    m_v27.load_state_dict(m_v30.state_dict())
    o_v30 = Optim510M(m_v30, Schedule(10, 64, v30_dynamics=True), consolidated=False)
    o_cons = Optim510M(m_cons, Schedule(10, 64, v30_dynamics=True), consolidated=True)
    o_v27 = Optim510M(m_v27, Schedule(10, 64, v30_dynamics=False), consolidated=False)
    o_v30.prepare(1)
    o_cons.prepare(1)
    o_v27.prepare(1)
    g_pv = torch.randn_like(m_v30.pointer.v.weight) * 0.05
    m_v30.pointer.v.weight.grad = g_pv.clone()
    m_cons.pointer.v.weight.grad = g_pv.clone()
    m_v27.pointer.v.weight.grad = g_pv.clone()
    o_v30.parts["muon"].step()
    o_cons.parts["muon"].step()
    o_v27.parts["muon"].step()
    pv_parity = diff(m_v30.pointer.v.weight, m_cons.pointer.v.weight)
    pv_delta = diff(m_v30.pointer.v.weight, m_v27.pointer.v.weight)
    require(pv_parity < 1e-5 and pv_delta > 1e-4, "pointer.v HeadMuon parity or split effect")

    # 3. Finite guard must catch NaN in NorMuon params (which are excluded from ZClip4 buckets).
    m_nan = Kora510M(mini_510m(v30_dynamics=True))
    o_nan = Optim510M(m_nan, Schedule(10, 64, v30_dynamics=True))
    rates = o_nan.prepare(1)
    for p in m_nan.parameters():
        p.grad = torch.zeros_like(p)
    m_nan.layers[0].up.weight.grad.fill_(float("nan"))
    before_w = copy.deepcopy(m_nan.state_dict())
    before_o = copy.deepcopy(o_nan.state_dict())
    expect(FloatingPointError, o_nan.step, rates, torch.tensor(1.0), None, None)
    exact(before_w, m_nan.state_dict(), "nan_muon_weights")
    exact(before_o, o_nan.state_dict(), "nan_muon_optim")
    return dict(active_ceil=round(got_norm, 6), pointer_v_parity=pv_parity,
                pointer_v_split_delta=round(pv_delta, 6), muon_nan_guarded=True)


def e4_hashguard_d1():
    seed_everything(304, CPU)
    vocab = torch.nn.Parameter(torch.randn(32, 8))
    t0 = torch.nn.Parameter(torch.randn(4 * 16, 4))
    t1 = torch.nn.Parameter(torch.randn(4 * 16, 4))
    opt = BalancedNesterov(
        [dict(group="tied_vocab", params=[vocab], lr=0.001),
         dict(group="static_engram", params=[t0, t1], lr=0.005)],
        hash_guard=True,
        bos_safe=True,
    )
    old_v, old_t0, old_t1 = vocab.detach().clone(), t0.detach().clone(), t1.detach().clone()
    vocab.grad = torch.randn_like(vocab)
    vocab.grad[0] = torch.full((8,), 5.0)  # Large outlier BOS gradient
    t0.grad = torch.randn_like(t0)
    t1.grad = torch.randn_like(t1)
    t0.grad[::3] = 0.0
    t1.grad[1::2] = 0.0

    beta = 0.95
    rate_v = 0.001 * reference.SINK_GAMMA
    rate_e = 0.005 * reference.SINK_GAMMA

    # Closed-form BOS-safe D1 oracle (row 0 excluded from SNR mean & drift centering).
    gv_nb = vocab.grad[1:].float()
    rn_v = torch.linalg.vector_norm(gv_nb, dim=-1, keepdim=True)
    gv_full = torch.cat((vocab.grad[:1].float(), gv_nb * (rn_v / (rn_v + 0.25 * rn_v.mean()))), dim=0)
    d_v = reference.balance_direction(gv_full.lerp((1.0 - beta) * gv_full, beta))
    exp_v = old_v - rate_v * d_v
    prev_mean = old_v[1:].mean(0, keepdim=True)
    exp_v_nb = exp_v[1:] - (exp_v[1:].mean(0, keepdim=True) - prev_mean) - (0.10 * rate_v) * prev_mean
    exp_v = torch.cat((exp_v[:1], exp_v_nb), dim=0)

    # Closed-form E4 HashGuard oracle on both tables (wd 0.004 and 0.015).
    def e4_oracle(old_w, g_raw, wd_hash):
        w = old_w.float().view(4, -1, old_w.size(-1))
        g = g_raw.float().view_as(w)
        rho = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
        hit = rho > 0.0
        act_mean = rho.sum(dim=1, keepdim=True) / hit.sum(dim=1, keepdim=True).clamp_min(1)
        snr = torch.where(hit, rho / (rho + 0.25 * act_mean.clamp_min(1e-8)), 0.0)
        g_snr = g * snr
        m = (1.0 - beta) * g_snr
        look = torch.lerp(g_snr, m, beta)
        u_bal = reference.balance_direction(look.reshape(-1, old_w.size(-1))).view_as(g)
        wd_eff = wd_hash * (1.0 - 0.85 * snr)
        return (w * (1.0 - rate_e * wd_eff) - torch.where(hit, rate_e * u_bal, 0.0)).view_as(old_w)

    exp_t0 = e4_oracle(old_t0, t0.grad, 0.004)
    exp_t1 = e4_oracle(old_t1, t1.grad, 0.015)

    opt.step()
    err_v = diff(vocab, exp_v)
    err_bos = diff(vocab[0], old_v[0] - rate_v * d_v[0])
    err_t0 = diff(t0, exp_t0)
    err_t1 = diff(t1, exp_t1)
    require(max(err_v, err_bos, err_t0, err_t1) < 5e-7,
            f"E4/D1 oracle drift: {(err_v, err_bos, err_t0, err_t1)}")
    # Unhit rows decay strictly by (1 - rate * wd_hash) with zero step.
    unhit_err_t0 = diff(t0[::3], old_t0[::3] * (1.0 - rate_e * 0.004))
    unhit_err_t1 = diff(t1[1::2], old_t1[1::2] * (1.0 - rate_e * 0.015))
    require(max(unhit_err_t0, unhit_err_t1) < 5e-7, "E4 unhit collision decay mismatch")
    return dict(d1_bos_safe_max_abs=err_v, bos_row_unshifted_err=err_bos,
                e4_t0_max_abs=err_t0, e4_t1_max_abs=err_t1,
                unhit_decay_err=max(unhit_err_t0, unhit_err_t1))


def e5_headkv_streambalance():
    seed_everything(305, CPU)
    # 1. Exact 510M Q/KV/pointer.v logical layouts & alignment.
    cfg = Config510M(v30_dynamics=True)
    require(logical_layout(cfg, "layers.0.q.weight", torch.empty(768, 768)) == ((12, 64, 768),), "510M Q layout")
    require(logical_layout(cfg, "layers.0.kv.weight", torch.empty(512, 768)) == ((2, 256, 768),), "510M E5 KV layout")
    require(logical_layout(cfg, "pointer.v.weight", torch.empty(64, 768)) == ((2, 32, 768),), "510M E3 pv layout")
    cfg_leg = Config510M(v30_dynamics=False)
    require(logical_layout(cfg_leg, "layers.0.kv.weight", torch.empty(512, 768))
            == ((4, 64, 768), (1, 256, 768)), "510M legacy KV layout")

    # 2. Soft mHC2 0.50 ceiling guard exact check.
    p = torch.nn.Parameter(torch.zeros(4, 16))
    with torch.no_grad():
        p[0, 0] = 0.25   # <= 0.50: must stay bit-exact
        p[1, 0] = 0.50   # == 0.50: must stay bit-exact
        p[2, 0] = 1.00   # > 0.50: shrink = 0.5
        p[3, 0] = 2.00   # > 0.50: shrink = 0.75
    before = p.detach().clone()
    ctrl_lr = 0.0032
    e5_anchor_hc_projs_([p], ctrl_lr)
    exact(p[:2], before[:2], "mhc2_below_ceiling")
    exp2 = 1.00 - 0.005 * ctrl_lr * 1.00 * (1.0 - 0.50 / 1.00)
    exp3 = 2.00 - 0.005 * ctrl_lr * 2.00 * (1.0 - 0.50 / 2.00)
    err_hc = max(abs(float(p[2, 0].detach()) - exp2), abs(float(p[3, 0].detach()) - exp3))
    require(err_hc < 1e-7, f"mHC2 ceiling guard mismatch: {err_hc}")

    # 3. Scale-safe 3% [128, 4096] Tri-SWA window across horizons.
    horizons = {4: 4, 2000: 128, 20000: 600, 228882: 4096, 343000: 4096}
    for steps, expected_win in horizons.items():
        got = swa_window_size(steps, scale_safe=True)
        require(got == expected_win, f"E5 Tri-SWA window at {steps}: got {got}, expected {expected_win}")
        swa = TriSWA(steps, scale_safe=True)
        require(swa.window == expected_win and len(swa.indices) <= 16 and swa.indices[-1] == steps,
                f"TriSWA indices invalid at {steps}")
    return dict(q_split=[12, 64, 768], kv_split=[2, 256, 768], mhc2_below_ceiling_bit_exact=True,
                mhc2_above_ceiling_err=err_hc, scale_safe_windows=horizons)


def zero_host_sync_ast():
    """Static AST audit asserting zero host syncs inside hot training and v3.0 dynamics paths."""
    banned = {"item", "tolist", "cpu", "numpy", "synchronize"}
    targets = {
        "sigreg_510m.py": {
            ("AdaFastSIGRegFn", "forward"),
            ("AdaFastSIGRegFn", "backward"),
            ("MaskedSIGReg", "ada_forward"),
            ("FastSIGRegFn", "forward"),
            ("FastSIGRegFn", "backward"),
        },
        "optim_510m.py": {
            ("SpikeOnlyZClip", "norm"),
            ("SpikeOnlyZClip", "apply"),
            ("DisjointZClip", "norm"),
            ("DisjointZClip", "apply"),
            ("BalancedNesterov", "step"),
            (None, "e5_anchor_hc_projs_"),
        },
        "model_510m.py": {
            (None, "commit_load"),
            (None, "_semantic_body_4key"),
            ("Block", "forward"),
            ("DepthRoute", "forward"),
            ("DepthRoute", "forward_anchors"),
            ("Semantic", "forward"),
            ("Kora510M", "commit_usage"),
            ("Kora510M", "e2_group_weights"),
            ("Kora510M", "refresh_bf16_shadow"),
        },
        "blackwell_triton_ops.py": {
            (None, "triton_hc_read_rms"),
            (None, "triton_hc_write"),
            (None, "triton_hc_write_read_rms"),
            (None, "triton_depth_route"),
            (None, "triton_canon_conv"),
            (None, "triton_transpose_cast_bf16"),
            (None, "grouped_relu2"),
        },
        "train_510m_blackwell.py": {
            (None, "micro_step"),
        },
    }
    checked = []
    violations = {}
    for fname, wanted in targets.items():
        tree = ast.parse((ROOT / fname).read_text(encoding="utf-8"), filename=fname)
        found = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and (None, node.name) in wanted:
                found.add((None, node.name))
                bad = [f"L{s.lineno}:.{s.func.attr}()" for s in ast.walk(node)
                       if isinstance(s, ast.Call) and isinstance(s.func, ast.Attribute)
                       and s.func.attr in banned]
                label = f"{fname}:{node.name}"
                checked.append(label)
                if bad:
                    violations[label] = bad
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and (node.name, item.name) in wanted:
                        found.add((node.name, item.name))
                        bad = [f"L{s.lineno}:.{s.func.attr}()" for s in ast.walk(item)
                               if isinstance(s, ast.Call) and isinstance(s.func, ast.Attribute)
                               and s.func.attr in banned]
                        label = f"{fname}:{node.name}.{item.name}"
                        checked.append(label)
                        if bad:
                            violations[label] = bad
        require(found == wanted, f"Missing AST audit targets in {fname}: {wanted - found}")
    require(not violations, f"Host sync calls detected in hot paths: {violations}")
    return dict(checked_functions=len(checked), host_sync_violations=0, functions=sorted(checked))


def swa_gate():
    m = Kora510M(mini_510m())
    swa = TriSWA(4)
    for step in range(1, 5):
        with torch.no_grad():
            m.backout_beta.fill_(step)
        swa.record(m, step)
    require(not any(k.endswith((".ema", ".ema1", ".ema2")) for k in swa.means["tri_linear"]),
            "Tri-SWA must exclude optimizer-only load EMAs")
    require(abs(float(swa.means["tri_linear"]["backout_beta"])-3) < 1e-6, "Linear SWA")
    require(abs(float(swa.means["tri_quad"]["backout_beta"])-100/30) < 1e-6, "Quadratic SWA")
    before = copy.deepcopy(m.state_dict())
    published = []
    accepted = swa.evaluate_and_gate(m, lambda: abs(float(m.backout_beta)-3),
                                     lambda name: published.append((name, float(m.backout_beta))))
    require(accepted["accepted"] and published == [("tri_linear", 3.)], "SWA acceptance")
    exact(before, m.state_dict())
    rejected = swa.evaluate_and_gate(m, lambda: 1.)
    require(not rejected["accepted"] and rejected["candidate"] == "raw", "SWA tie must keep raw")

    def broken():
        if float(m.backout_beta) != 4.:
            raise OSError("Interrupted probe")
        return 2.

    expect(OSError, swa.evaluate_and_gate, m, broken)
    exact(before, m.state_dict())
    require(m.training, "Probe must restore training mode")
    return dict(linear_accepted=accepted["accepted"], tie_kept_raw=True, exception_restored_raw=True)


def routing():
    seed_everything(120, CPU)
    c = mini_510m()
    model = Kora510M(c)
    moe = model.layers[c.sites[0]].experts
    with torch.no_grad():
        moe.router.weight.zero_()
    z = torch.randn(2, 13, c.d, requires_grad=True)
    valid = torch.ones(z.shape[:2], dtype=torch.bool)
    routed, count = moe(z, valid)
    require(count.tolist() == [26., 26., 0., 0.], "First-max ties or dropped routes")
    oracle = sum(F.linear(F.relu(F.linear(z, moe.up[i])).square(), moe.down[i]) for i in (0, 1))
    output_error = diff(routed, oracle)
    require(output_error < 1e-6, "Collapsed-expert dispatch mismatch")
    routed.square().mean().backward()
    require(moe.router.weight.grad.norm() > 0. and not moe.up.grad[2:].any(), "Empty expert gradients")
    require(not moe.bias.any(), "Forward must not update load bias")
    ids = torch.randint(8, 24, (2, 22))
    ids[:, ::6] = 0
    _, info = model(ids, ids.roll(-1, 1))
    model.commit_usage(info["moe_counts"], info["sem_counts"])
    require(float(moe.bias[0]) < float(moe.bias[-1]), "Routing feedback direction")
    require(all(r.b1.abs().max() > 0. for r in model.semantic.values()), "Pooled SemBank commit")
    old = copy.deepcopy(model.state_dict())
    model.eval()
    model.commit_usage(info["moe_counts"], info["sem_counts"])
    exact(old, model.state_dict())
    return dict(dropless=True, tied_first_two=True, empty_expert_gradients=0.,
                expert_max_abs=output_error, commit_after_success=True, eval_is_read_only=True)



def _eager_pointer(ptr, h, x, y, w):
    """Independent, quadratic autograd oracle used only on tiny CPU inputs."""
    docs, _, a, b = document_layout(x, w.size(0))
    missing = w.size(0)
    pos = torch.arange(x.size(1))
    dist = pos[:, None]-pos[None, :]
    legal = ((dist >= 0)[None] & (docs[:, :, None] == docs[:, None, :])
             & (x[:, :, None] != BOS) & (x[:, None, :] != BOS) & (b[:, None, :] != missing))
    same = (x[:, :, None] == b[:, None, :]) & (b[:, None, :] != BOS)
    two = same & (b[:, :, None] == a[:, None, :]) & (a[:, None, :] != missing)
    confirmed = same & legal & (a[:, None, :] != missing)
    present = legal.any(-1)
    q = ptr._rms_head(ptr.q(h).unflatten(-1, (2, 32)), ptr.qn_w)
    k = ptr._rms_head(ptr.k(h).unflatten(-1, (2, 32)), ptr.kn_w)
    k = F.pad(k[:, :-1], (0, 0, 0, 0, 1, 0))
    v = ptr.v(h).unflatten(-1, (2, 32))
    ctrl = ptr.head_ctrl(h)
    peaks, sharps, lifts, contexts, masses = [], [], [], [], []
    for j in range(2):
        scale = ptr.log_scale[j].clamp(math.log(.125), math.log(4.)).exp()/math.sqrt(32)
        score = (q[:, :, j] @ k[:, :, j].mT)*scale + ptr.beta1[j]*same + ptr.beta2[j]*two
        diagonal = ctrl[..., 3] if j == 0 else ptr.self_bias_1.expand_as(ctrl[..., 3])
        score = (score + 2*ctrl[..., j+1].tanh()[..., None]*dist.clamp_min(0).float().log1p()
                 + 2*diagonal.tanh()[..., None]*(dist == 0))
        raw = score.masked_fill(~legal, -1e30).softmax(-1)*legal
        alignment = F.pad(raw[:, :-1, :-1], (1, 0, 1, 0))
        ratio = (legal.sum(-1, keepdim=True)-1).clamp_min(0)*alignment
        local = (ratio.log1p()-math.log(2)).clamp_max(3.)*confirmed
        lift = ((ratio*confirmed).sum(-1).log1p()-confirmed.sum(-1).float().log1p()).clamp(-3, 3)
        score = (score+ptr.witness[j].credit*local).masked_fill(~legal, -1e30)
        alpha = score.softmax(-1)*legal
        peaks.append(score.amax(-1).masked_fill(~present, 0.))
        sharps.append(alpha.amax(-1).clamp_min(1e-6).log().masked_fill(~present, 0.))
        lifts.append(lift)
        contexts.append(alpha @ v[:, :, j])
        masses.append((alpha*(y[:, :, None] == x[:, None, :])).sum(-1))
    pi = (ctrl[..., 0] + sum(ptr.u_cmp[i]*(p[0]-p[1])
          for i, p in enumerate((peaks, sharps, lifts)))).sigmoid()
    mass = pi*masses[0]+(1-pi)*masses[1]
    peak = pi*peaks[0]+(1-pi)*peaks[1]
    gate = ptr.gate(torch.cat([h, *contexts, peak[..., None]], -1)).squeeze(-1)
    gate = (gate + pi*ptr.witness[0].trust*lifts[0] + (1-pi)*ptr.witness[1].trust*lifts[1]
            + ptr.w_sharp[0]*sharps[0] + ptr.w_sharp[1]*sharps[1])
    logits = F.linear(h, w)
    logp = logits.log_softmax(-1)
    confidence = logp.amax(-1).detach().clamp(-12., 0.)
    lam = (gate+ptr.confidence*((confidence+3.)/3)).sigmoid().masked_fill(~present, 0.)
    base = -logp.gather(-1, y.clamp_min(0)[..., None]).squeeze(-1)
    mix = -((1-lam)*(-base).exp()+lam*mass).log()
    penalty = 1e-4*logits.logsumexp(-1).square()
    valid = y >= 0
    loss = (mix+.08*base+penalty).masked_fill(~valid, 0.).sum()/valid.sum().clamp_min(1)
    return loss, mix.masked_fill(~valid, 0.), lam, mass


def pointer_parity():
    seed_everything(829, CPU)
    c = mini_510m()
    ptr = DualCopyDoc(c).eval()
    with torch.no_grad():
        ptr.u_cmp.normal_(0., .2)
        ptr.head_ctrl.weight.normal_(0., .12)
        ptr.w_sharp.normal_(0., .1)
        ptr.self_bias_1.fill_(.25)
    b, t = 2, 77
    x = torch.randint(8, 15, (b, t))
    x[:, [0, 1, 24, 45, 64, 66]] = 0
    y = torch.randint(8, 15, (b, t))
    y[:, ::8] = IGNORE
    docs, _, a, previous = document_layout(x, c.vocab)
    h = torch.randn(b, t, c.d, requires_grad=True)
    w = (torch.randn(c.vocab, c.d)*.1).requires_grad_()
    inputs = (h, w, *ptr.parameters())
    expected = _eager_pointer(ptr, h, x, y, w)
    gradients = torch.autograd.grad(expected[0], inputs)
    stored = []

    def inspect_tensor(tensor):
        stored.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(inspect_tensor, lambda t: t):
        pointer = ptr(h, x, a, previous, docs, y)
        ce = flash.FusedLinearCopyCE(17, use_triton=False)
        out = ce(h, w, y, pointer, anchor_weight=torch.tensor(.08), z_loss=1e-4)
    require(not any(shape[-2:] in ((t, t), (b*t, c.vocab)) for shape in stored),
            "Quadratic pointer or full logit block retained for backward")
    result = out["loss"], out["mix"], out["lam"], pointer["target_mass"]
    grads = torch.autograd.grad(out["loss"], inputs)
    maximum = max(diff(i, j) for i, j in zip(result, expected, strict=True))
    grad_error = max(diff(i, j) for i, j in zip(grads, gradients, strict=True))
    require(maximum < 1e-5 and grad_error < 1e-5, "Tiled pointer drift")
    m = Kora510M(c).eval()
    with torch.no_grad():
        m.pointer.load_state_dict(ptr.state_dict())
        final_y = y.clone()
        final_y[:, -1] = x[:, -1]
        _, details = m(x, final_y)
        prob = next_probabilities(m, x)
        err = diff(prob.gather(1, x[:, -1:]).log(), -details["mix"][:, -1:])
        require(err < 1e-5 and diff(prob.sum(1), torch.ones(b)) < 1e-6, "Probe mixture mismatch")
    return dict(max_forward=maximum, max_backward=grad_error, gradient_tensors=len(grads),
                next_probability_nll_max_abs=err, saved_quadratic=0, saved_full_logits=0)


def sigreg_and_mtp():
    seed_everything(1453, CPU)
    cfg = mini_510m(enable_mtp=True)
    base = Kora510M(cfg)
    x = torch.randint(8, 29, (2, 31))
    x[:, [0, 6, 12, 13]] = 0
    y = x.roll(-1, 1)
    baseline = base.eval()(x, y)[1]["mix"]
    scores = {}
    for kind in ("sem", "depth", "both", "e2", "e2_depth"):
        m = Kora510M(replace(cfg, sigreg=kind))
        m.load_state_dict(base.state_dict())
        with torch.no_grad():
            exact(baseline, m.eval()(x, y)[1]["mix"])
        m.train()
        _, record = m(x, y)
        aux = record["sigreg"]
        scores[kind] = float(aux.detach())
        require(scores[kind] > 0., "Missing SIGReg term")
        if kind in ("sem", "e2"):
            qgrad, egrad = torch.autograd.grad(aux, (m.semantic["1"].query.weight, m.emb.weight),
                                              allow_unused=True, retain_graph=True)
            require(qgrad.norm() > 0 and egrad is None, "Semantic SIGReg must detach trunk features")
        elif kind in ("depth", "e2_depth"):
            require(torch.autograd.grad(aux, m.emb.weight, retain_graph=True)[0].norm() > 0,
                    "Depth SIGReg detached")
        (record["main"] + .3*record["draft"]).backward()
        require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()),
                "Nonfinite or missing mini-model gradients")
        require(not record["draft_nll"][record["rel"].eq(0)].any(), "Draft crosses a boundary")
    return dict(zero_inference_parameters=True, eval_identical=True, training_penalties=scores,
                detached_sem_input=True, depth_backprop=True, mtp_masked_at_bos_and_window_start=True)


def import_contract():
    packages = set()
    pyfiles = sorted(ROOT.glob("*.py"))
    for path in pyfiles:
        source = path.read_text(encoding="utf-8")
        require(not re.search(r"[A-Za-z]:[\\/]", source), "Drive path in package")
        require(not re.search(r"[\u0400-\u052f]", source), "Non-English source text")
        tree = ast.parse(source, filename=path.name)
        compile(tree, path.name, "exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                packages.update(t.name.split(".")[0] for t in node.names)
            elif isinstance(node, ast.ImportFrom):
                packages.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if path.name != "blackwell_triton_ops.py":
                    require(node.func.attr not in ("grouped_mm", "_grouped_mm", "_scaled_grouped_mm"),
                            "Capture-unsafe native grouped GEMM call outside guarded dispatcher")
    # Ensure sm_120 never uses native grouped_mm fallback.
    ops_src = (ROOT / "blackwell_triton_ops.py").read_text(encoding="utf-8")
    require("in (9, 10)" in ops_src, "Native grouped_mm must stay guarded to sm_90/sm_100 only")
    local = {f.stem for f in pyfiles}
    require(packages <= set(sys.stdlib_module_names) | local | {"torch", "triton", "numpy"},
            "Unexpected external runtime import")
    for module, names in ((ops, ("ConsolidatedNorMuon", "sinkhorn_triton_step", "sinkhorn_triton_direction",
                                  "triton_hc_read", "triton_hc_read_rms", "triton_hc_write",
                                  "triton_hc_write_read_rms", "triton_depth_route",
                                  "triton_canon_conv", "triton_transpose_cast_bf16", "grouped_relu2")),
                          (flash, ("apply_flash_dual_copydoc", "FusedLinearCopyCE", "flash_copydoc_forward"))):
        require(Path(module.__file__).resolve().parent == ROOT, "Imported nonlocal kernels")
        require(all(callable(getattr(module, name, None)) for name in names), "Incomplete kernel interface")
    inspect.signature(flash.apply_flash_dual_copydoc).bind(None, None, None, None, None, doc_id=None,
                                                         y=None, bos_id=0, missing_id=32768, use_triton=True)
    inspect.signature(ops.grouped_relu2).bind(None, None, None, None)
    return dict(files=len(pyfiles), local_kernels=True, native_grouped_mm_calls=0,
                dependencies=sorted(packages - local - set(sys.stdlib_module_names)))



def accumulation():
    from train_510m_blackwell import micro_step

    seed_everything(11, CPU)
    c = replace(mini_510m(enable_mtp=True, sigreg="off"), dropout=0., pointer_dropout=0.)
    full = Kora510M(c)
    split = copy.deepcopy(full)
    x = torch.randint(8, 24, (4, 17))
    x[:, 0] = 0
    x[:2, 4::5] = 0
    y = torch.randint(8, 24, x.shape)
    y[0, :] = IGNORE
    y[1, 5:] = IGNORE
    y[2, 6] = 0
    valid = (y >= 0) & (y != BOS)
    draft = valid & x.ne(BOS)
    draft[:, 0] = False
    loss, info = full(x, y)
    loss.backward()
    aggregated = []
    for sl in (slice(0, 2), slice(2, 4)):
        primary = float(valid[sl].sum()/valid.sum())
        aux = float(draft[sl].sum()/draft.sum())
        factors = torch.tensor([primary, c.mtp_weight*aux, 1./int(valid.sum()), aux, .5])
        aggregated.append(micro_step(split, x[sl], y[sl], factors))
    metrics, routes, sem, sem_gates = [a+b for a, b in zip(*aggregated, strict=True)]
    exact(routes, info["moe_counts"])
    exact(sem, info["sem_counts"])
    gate_err = diff(sem_gates, info["sem_gate_sums"] / float(valid.sum()))
    error = diff(loss, metrics[0])
    gradients = max(diff(a.grad, b.grad) for a, b in zip(full.parameters(), split.parameters(), strict=True))
    require(error < 1e-5 and gradients < 1e-5 and gate_err < 1e-6, "Incorrect masked accumulation")
    return dict(loss_max_abs=error, gradient_max_abs=gradients, sem_gate_max_abs=gate_err,
                main_targets=int(valid.sum()), mtp_targets=int(draft.sum()), load_counts_exact=True)


def cli_smoke(root):
    train = root/"cli_train"
    fixture(train, shards=2)
    val, probe = root/"val", root/"probe"
    val.mkdir()
    probe.mkdir()
    for i, name in enumerate(DOMAINS):
        src = root/f"source-{i}"
        fixture(src, seed=i, docs=8, shards=1, masked=False)
        (val/f"{name}.bin").write_bytes((src/"shard-0.bin").read_bytes())
    vocab = {s: i for i, s in enumerate(SPECIAL)}
    vocab.update({str(i): i for i in range(len(SPECIAL), 128)})
    tok = root/"test-tokenizer.json"
    atomic_json(tok, dict(model=dict(type="BPE", vocab=vocab), decoder=dict(type="ByteLevel")))
    for name in ("arc", "lambada", "mbpp"):
        sample = dict(prefix=[0, 14, 15, 16], target=[18, 19], choices=[[11, 12], [13]], answer=1)
        (probe/f"{name}.jsonl").write_text(json.dumps(sample)+"\n", encoding="utf-8")
    hook = probe/"hook.py"
    hook.write_text("def run(*, model, step, tasks):\n    return dict(step=step, tasks=tasks)\n",
                    encoding="utf-8")
    run, draft, legacy_run = root/"cli", root/"draft", root/"cli_v27"

    def run_process(*args):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run([sys.executable, "-B", str(ROOT/"train_510m_blackwell.py"), *args],
                              cwd=root, env=env, text=True, capture_output=True, timeout=180)
        if proc.returncode:
            raise RuntimeError(f"Trainer subprocess failed ({proc.returncode})\n{proc.stderr[-1800:]}")
        return [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]

    common = ["--mini", "--data", str(train), "--eval-dir", str(val), "--tokenizer", str(tok),
              "--eval-windows", "1", "--window-docs", "7", "--eval-every", "2", "--log-every", "1"]
    # 1. Default --v30-dynamics (E2+E3+E4+E5) CLI resume, eval, probes, export, frozen MTP.
    args = [*common, "--run-dir", str(run), "--probe-dir", str(probe),
            "--probe-hook", str(hook), "--probe-every", "2"]
    first = run_process(*args, "--stop-after", "2")
    second = run_process(*args)
    require(first[-1]["event"] == "paused" and second[0]["event"] == "resume"
            and second[0]["step"] == 2 and second[-1]["event"] == "complete", "CLI resume")
    require(first[0]["v30_dynamics"] is True and first[0]["sigreg"] == "e2", "Default v3.0 CLI flags")
    probe_scores = next(row["scores"] for row in first if row["event"] == "probes")
    require(set(probe_scores) == {"arc", "lambada", "mbpp", "external"}, "Probe integration")
    val_scores = next(row["domains"] for row in first if row["event"] == "eval")
    require(set(val_scores) == set(DOMAINS) and all(0. < v["bpb"] < 100. for v in val_scores.values()),
            "BPB integration")
    logs = [json.loads(line) for line in (run/"telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    steps = [r for r in logs if r["event"] == "train"]
    require([r["step"] for r in steps] == [1, 2, 3, 4], "CLI skipped or repeated an update")
    require(all(set(r["grad_norm"]) == {"vocab", "trunk_adam", "ptr_vec", "hc_route"} for r in steps),
            "ZClip4 telemetry buckets missing")
    require(all(r["peak_vram_bytes"] == 0 and r["cu_estimate"] == 0 and r["mfu"] is None for r in steps),
            "CPU telemetry")
    joined = run_process(*common, "--run-dir", str(draft), "--mtp-only-from", str(run/"export.pt"))
    require(joined[-1]["event"] == "complete", "Frozen draft training")
    selection = next(row for row in joined if row["event"] == "selection")
    require(all(v["objective"] == "draft" for v in selection["evaluations"]), "Wrong draft selection metric")
    export = torch.load(run/"export.pt", map_location="cpu", weights_only=True)
    frozen = torch.load(draft/"export.pt", map_location="cpu", weights_only=True)
    exact(export["weights"], {k: v for k, v in frozen["weights"].items() if not k.startswith("mtp.")})
    require(any(k.startswith("mtp.") for k in frozen["weights"]), "Draft missing from export")
    require(export["meta"]["tokenizer_sha256"] == sha256_file(tok), "Tokenizer binding")

    # 2. Legacy --no-v30-dynamics CLI run confirms clean fallback to v2.7 dynamics and identical export contract.
    legacy = run_process(*common, "--no-v30-dynamics", "--run-dir", str(legacy_run))
    require(legacy[0]["v30_dynamics"] is False and legacy[0]["sigreg"] == "off"
            and legacy[-1]["event"] == "complete", "Legacy v2.7 CLI fallback")
    leg_steps = [r for r in legacy if r["event"] == "train"]
    require(all(set(r["grad_norm"]) == {"trunk", "control", "canon"} and r["e2_lambda"] == 0.0
                for r in leg_steps), "Legacy v2.7 telemetry mismatch")
    leg_export = torch.load(legacy_run/"export.pt", map_location="cpu", weights_only=True)
    require(set(leg_export["weights"]) == set(export["weights"])
            and leg_export["meta"]["architecture"] == export["meta"]["architecture"] == "kora-v2.7plus-relu2",
            "v3.0 vs v2.7 export schema drift")
    return dict(fresh_process_resume=True, steps=[r["step"] for r in steps], independent_eval=True,
                heldout_domains=sorted(val_scores), probe_hooks=sorted(probe_scores),
                frozen_target_bit_exact=True, frozen_draft_gate="draft", export_format=export["meta"]["format"],
                v30_default_verified=True, legacy_v27_toggle_verified=True, synthetic_fixtures=True)


def production_stream(root):
    # One real 8,192-document planning window with 8 full-size global updates.
    directory = root/"global"
    directory.mkdir()
    rng = np.random.default_rng(411)
    lengths = rng.integers(16, 220, size=8192)
    lengths[:5] = [1023, 1024, 2049, 4095, 5391]
    total = 8*GLOBAL_TOKENS
    adjustment = total-int(lengths.sum())
    lengths[5:] += adjustment//(len(lengths)-5)
    lengths[5:5+adjustment % (len(lengths)-5)] += 1
    require(lengths.min() > 0 and lengths.sum() == total, "Global fixture")
    data = rng.integers(8, 32768, size=total+len(lengths), dtype=np.uint16)
    ends = np.cumsum(lengths+1)-1
    data[np.r_[0, ends[:-1]+1]] = 0
    data[ends] = 1
    data.tofile(directory/"corpus.bin")
    expected = data[:-1].astype(np.int64)*65536+data[1:]
    expected = expected[data[1:] != 0]
    plan = Curriculum(8)
    stream = PackedStream(directory, seed=39)
    observed = []
    transitions = []
    try:
        for i in range(1, 9):
            t = plan.context(i)
            batch = GLOBAL_TOKENS//t
            if i in (5, 7):
                clone = PackedStream(directory, seed=0)
                clone.load_state_dict(stream.state_dict())
                try:
                    other = clone.next_batch(batch//2, t)
                finally:
                    clone.source.close()
            x, y = stream.next_batch(batch, t)
            if i in (5, 7):
                exact(other, (x[:batch//2], y[:batch//2]))
                transitions.append(t)
            require(x.numel() == GLOBAL_TOKENS and bool((y > 0).all()), "Global batch")
            observed.append((x*65536+y).flatten().numpy())
        require(stream.token_count == total and stream.available == 0, "Global token accounting")
        require(np.array_equal(np.sort(expected), np.sort(np.concatenate(observed))), "Global FFD coverage")
    finally:
        stream.source.close()
    return dict(documents=len(lengths), positions=total, context_resumes=transitions,
                global_batch=GLOBAL_TOKENS, repeated=0, skipped=0, padding=0)


def replay_guard():
    import train_510m_blackwell as tb
    from train_510m_blackwell import CapturedMicrobatch, _check_replay, _gradient_sample
    model = Kora510M(mini_510m())
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    sample = _gradient_sample(model)
    original = (torch.ones(9), torch.ones(3, 4), torch.ones(3, 2, 2, 8), torch.ones(3), sample)
    _check_replay(original, tuple(t.clone() for t in original))
    for j in range(len(original)):
        altered = tuple(t.clone() for t in original)
        altered[j].flatten()[0] += 1.
        expect(RuntimeError, _check_replay, original, altered)
    # Verify 3 side-stream warmup passes in CapturedMicrobatch source.
    src = inspect.getsource(CapturedMicrobatch.__init__)
    require("range(3)" in src, "CapturedMicrobatch must run 3 side-stream warmup iterations")
    # Verify TrainingEngine reuses staging buffers within shape and reallocates across shapes.
    opt = Optim510M(model, Schedule(4, 64))
    engine = TrainingEngine(model, opt, None, Curriculum(4, 64, (8, 16, 32)), 2)
    f = torch.ones(5)
    a0 = engine._stage_host(0, torch.zeros((4, 8), dtype=torch.long), torch.ones((4, 8), dtype=torch.long), f)
    a1 = engine._stage_host(0, torch.ones((4, 8), dtype=torch.long), torch.zeros((4, 8), dtype=torch.long), f)
    require(a0[0].data_ptr() == a1[0].data_ptr() and a0[1].data_ptr() == a1[1].data_ptr(),
            "Staging host buffers were reallocated for identical shape")
    b0 = engine._stage_host(0, torch.zeros((2, 16), dtype=torch.long), torch.ones((2, 16), dtype=torch.long), f)
    require(b0[0].shape == (2, 16) and b0[0].data_ptr() != a0[0].data_ptr(),
            "Staging host buffers failed to resize on context transition")
    # Verify explicit --mini --vocab 32768 configuration and --v30-dynamics / --no-v30-dynamics toggles.
    mini32 = tb.arguments(["--dry-run-budget", "--mini", "--vocab", "32768", "--context", "1024"])
    cfg32, _, sch32 = tb.configuration(mini32)
    require(cfg32.vocab == 32768 and cfg32.context == 1024 and cfg32.v30_dynamics and cfg32.sigreg == "e2"
            and sch32.v30_dynamics, "Mini 32K/v3.0 CLI default failed")
    leg_ns = tb.arguments(["--dry-run-budget", "--mini", "--no-v30-dynamics"])
    cfg_leg, _, sch_leg = tb.configuration(leg_ns)
    require(not cfg_leg.v30_dynamics and cfg_leg.sigreg == "off" and not sch_leg.v30_dynamics,
            "Legacy --no-v30-dynamics toggle failed")
    return dict(cpu_comparator=True, stale_outputs_rejected=5, warmup_iters=3,
                pinned_buffer_reused=True, mini_32k_override=True, v30_cli_toggle=True,
                hardware_capture_executed=False)


def planning():
    budgets = {}
    for goal in (30_000_000_000, 45_000_000_000):
        n = math.ceil(goal/GLOBAL_TOKENS)
        plan = Curriculum(n)
        budget = estimate_budget(Config510M(), plan, Schedule(n), requested_tokens=goal)
        require(0 <= budget["scheduled_tokens"]-goal < GLOBAL_TOKENS, "Final partial step")
        require(sum(p["tokens"] for p in budget["phases"]) == n*GLOBAL_TOKENS, "Token budget")
        require([p["microbatch"] for p in budget["phases"]] == [64, 32, 16], "Microbatch arithmetic")
        require(all(p["microbatch"]*p["context"]*p["accum"] == GLOBAL_TOKENS for p in budget["phases"]),
                "Global batch changed")
        budgets[str(goal)] = dict(scheduled=budget["scheduled_tokens"], steps=n, wsd=budget["wsd"],
                                  phase_steps=[p["steps"] for p in budget["phases"]],
                                  estimated_cu=round(budget["estimated_cu"], 3))
    return dict(budgets=budgets, estimated_only=True, train_matrix_flops_per_position=[
        Config510M().matrix_flops(t)["train"] for t in (1024, 2048, 4096)])


def pass4_hc_read_rms():
    """Verify fused triton_hc_read_rms forward & autograd parity against triton_hc_read + F.rms_norm."""
    seed_everything(4041, CPU)
    worst_fwd = 0.0
    worst_bwd = 0.0
    for d in (13, 64, 768):
        x0 = torch.randn(2, 5, 2, d, dtype=torch.float32)
        pw0 = torch.randn(4, 2 * d, dtype=torch.float32) * 0.05
        rw0 = torch.ones(d, dtype=torch.float32) + 0.1 * torch.randn(d, dtype=torch.float32)
        gy = torch.randn(2, 5, d, dtype=torch.float32) * 0.05
        gp, gw0, gw1 = (torch.randn(2, 5, 1, dtype=torch.float32) * 0.05 for _ in range(3))

        # 1. Exact FP32 forward + full backward parity
        x_f = x0.clone().requires_grad_(True)
        pw_f = pw0.clone().requires_grad_(True)
        rw_f = rw0.clone().requires_grad_(True)
        y_f, (p_f, w0_f, w1_f) = ops.triton_hc_read_rms(x_f, pw_f, rw_f, eps=1e-5, out_bf16=False)
        dx_f, dpw_f, drw_f = torch.autograd.grad(
            (y_f, p_f, w0_f, w1_f), (x_f, pw_f, rw_f), (gy, gp, gw0, gw1)
        )

        x_r = x0.clone().requires_grad_(True)
        pw_r = pw0.clone().requires_grad_(True)
        rw_r = rw0.clone().requires_grad_(True)
        h_r, (p_r, w0_r, w1_r) = ops.triton_hc_read(x_r, pw_r)
        y_r = F.rms_norm(h_r, (d,), rw_r, 1e-5)
        dx_r, dpw_r, drw_r = torch.autograd.grad(
            (y_r, p_r, w0_r, w1_r), (x_r, pw_r, rw_r), (gy, gp, gw0, gw1)
        )
        worst_fwd = max(worst_fwd, diff(y_f, y_r), diff(p_f, p_r), diff(w0_f, w0_r), diff(w1_f, w1_r))
        worst_bwd = max(worst_bwd, diff(dx_f, dx_r), diff(dpw_f, dpw_r), diff(drw_f, drw_r))

        # 2. Partial-grad edge case (only y differentiated, dp=dw0=dw1=None)
        x_p = x0.clone().requires_grad_(True)
        pw_p = pw0.clone().requires_grad_(True)
        rw_p = rw0.clone().requires_grad_(True)
        y_p, _ = ops.triton_hc_read_rms(x_p, pw_p, rw_p, eps=1e-5, out_bf16=False)
        dx_p, dpw_p, drw_p = torch.autograd.grad(y_p, (x_p, pw_p, rw_p), gy)
        x_pr = x0.clone().requires_grad_(True)
        pw_pr = pw0.clone().requires_grad_(True)
        rw_pr = rw0.clone().requires_grad_(True)
        h_pr, _ = ops.triton_hc_read(x_pr, pw_pr)
        y_pr = F.rms_norm(h_pr, (d,), rw_pr, 1e-5)
        dx_pr, dpw_pr, drw_pr = torch.autograd.grad(y_pr, (x_pr, pw_pr, rw_pr), gy)
        worst_bwd = max(worst_bwd, diff(dx_p, dx_pr), diff(dpw_p, dpw_pr), diff(drw_p, drw_pr))

        # 3. BF16 output mode (out_bf16=True) parity against .to(bfloat16)
        x_b = x0.clone().requires_grad_(True)
        pw_b = pw0.clone().requires_grad_(True)
        rw_b = rw0.clone().requires_grad_(True)
        y_b, (p_b, w0_b, w1_b) = ops.triton_hc_read_rms(
            x_b, pw_b, rw_b, eps=1e-5, out_bf16=True, bf16_proj=False
        )
        require(y_b.dtype == torch.bfloat16 and p_b.dtype == torch.float32, "BF16 output dtype mismatch")
        require(diff(y_b, y_r.to(torch.bfloat16)) == 0.0, "BF16 output value mismatch")
        gy_b = gy.to(torch.bfloat16)
        dx_b, dpw_b, drw_b = torch.autograd.grad(
            (y_b, p_b, w0_b, w1_b), (x_b, pw_b, rw_b), (gy_b, gp, gw0, gw1)
        )
        x_br = x0.clone().requires_grad_(True)
        pw_br = pw0.clone().requires_grad_(True)
        rw_br = rw0.clone().requires_grad_(True)
        h_br, (p_br, w0_br, w1_br) = ops.triton_hc_read(x_br, pw_br)
        y_br = F.rms_norm(h_br, (d,), rw_br, 1e-5).to(torch.bfloat16)
        dx_br, dpw_br, drw_br = torch.autograd.grad(
            (y_br, p_br, w0_br, w1_br), (x_br, pw_br, rw_br), (gy_b, gp, gw0, gw1)
        )
        worst_bwd = max(worst_bwd, diff(dx_b, dx_br), diff(dpw_b, dpw_br), diff(drw_b, drw_br))

    require(worst_fwd < 1e-5 and worst_bwd < 1e-5, f"hc_read_rms parity drift: {(worst_fwd, worst_bwd)}")
    return dict(max_fwd_diff=worst_fwd, max_bwd_diff=worst_bwd, dims=[13, 64, 768],
                bf16_out_exact=True, partial_grad_exact=True)


def pass4_bf16_shadow():
    """Verify BF16Shadow has zero state_dict pollution, invariant data_ptr, and exact BF16 parity."""
    seed_everything(4042, CPU)
    cfg = replace(mini_510m(sigreg="e2"), dropout=0.0, pointer_dropout=0.0)
    base = Kora510M(cfg)
    base_sd_keys = set(base.state_dict())
    base_export_keys = set(base.export_weights())
    base_param_count = len(list(base.parameters()))
    base_buf_count = len(list(base.buffers()))
    base_census = base.census()
    expected_shadows = (
        cfg.layers * 6 + len(cfg.sites) * 2 + len(cfg.static_layers) + len(cfg.readers)
    )

    x = torch.randint(8, 40, (2, 24))
    x[:, [0, 12]] = BOS
    y = x.roll(-1, 1)

    results = {}
    for use_t in (False, True):
        m = copy.deepcopy(base)
        ref = copy.deepcopy(base)
        m.refresh_bf16_shadow(force=True, transpose_experts=use_t)

        # 1. Zero pollution of parameters, buffers, state_dict, census, export_weights
        require(set(m.state_dict()) == base_sd_keys, "BF16Shadow polluted state_dict")
        require(set(m.export_weights()) == base_export_keys, "BF16Shadow polluted export_weights")
        require(len(list(m.parameters())) == base_param_count, "BF16Shadow polluted parameters")
        require(len(list(m.buffers())) == base_buf_count, "BF16Shadow polluted buffers")
        require(m.census() == base_census, "BF16Shadow changed census")
        require(len(m._bf16_shadow) == expected_shadows, f"Unexpected shadow count {len(m._bf16_shadow)}")
        for key, buf in m._bf16_shadow.items():
            require(buf.dtype == torch.bfloat16 and buf.is_contiguous() and not buf.requires_grad,
                    f"Bad shadow tensor {key}")
        exp0 = m.layers[cfg.sites[0]].experts
        exp_up_s = m._bf16_shadow[f"layers.{cfg.sites[0]}.experts.up"]
        exp_shape = (cfg.experts, cfg.d, cfg.expert_width) if use_t else (cfg.experts, cfg.expert_width, cfg.d)
        require(tuple(exp_up_s.shape) == exp_shape, f"Wrong expert shadow shape {exp_up_s.shape}")

        # 2. Invariant data_ptr across in-place refresh
        ptrs_before = {k: v.data_ptr() for k, v in m._bf16_shadow.items()}
        with torch.no_grad():
            m.layers[0].q.weight.add_(0.01)
            exp0.up.add_(0.02)
            ref.layers[0].q.weight.add_(0.01)
            ref.layers[cfg.sites[0]].experts.up.add_(0.02)
        m.refresh_bf16_shadow()
        ptrs_after = {k: v.data_ptr() for k, v in m._bf16_shadow.items()}
        require(ptrs_before == ptrs_after, "BF16Shadow reallocated buffers on refresh")
        require(torch.equal(m._bf16_shadow["layers.0.q.weight"], m.layers[0].q.weight.to(torch.bfloat16)),
                "Dense shadow not refreshed")
        expected_exp = exp0.up.transpose(1, 2).to(torch.bfloat16) if use_t else exp0.up.to(torch.bfloat16)
        require(torch.equal(exp_up_s, expected_exp), "Expert shadow not refreshed")

        # 3. Exact BF16 forward & FP32 master gradient parity under BF16 autocast
        seed_everything(9999, CPU)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            loss_s, info_s = m(x, y)
        loss_s.backward()
        seed_everything(9999, CPU)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            loss_r, info_r = ref(x, y)
        loss_r.backward()
        fwd_err = max(diff(loss_s, loss_r), diff(info_s["mix"], info_r["mix"]),
                      diff(info_s["base"], info_r["base"]))
        grad_err = max(diff(ps.grad, pr.grad) for ps, pr in zip(m.parameters(), ref.parameters(), strict=True))
        require(fwd_err == 0.0 and grad_err == 0.0,
                f"BF16Shadow parity drift (transpose={use_t}): fwd={fwd_err}, grad={grad_err}")

        # 4. load_state_dict auto-refreshes shadows
        m.load_state_dict(base.state_dict())
        require(torch.equal(m._bf16_shadow["layers.0.q.weight"], base.layers[0].q.weight.to(torch.bfloat16)),
                "load_state_dict failed to refresh BF16Shadow")

        # 5. TriSWA.evaluate_and_gate keeps shadows synchronized during swap and restore
        swa = TriSWA(4)
        for step in range(1, 5):
            with torch.no_grad():
                m.layers[0].q.weight.fill_(float(step) * 0.1)
            swa.record(m, step)
        m.refresh_bf16_shadow()
        seen_shadow_sync = []

        def _probe():
            ok = torch.equal(m._bf16_shadow["layers.0.q.weight"], m.layers[0].q.weight.to(torch.bfloat16))
            seen_shadow_sync.append(ok)
            return float(m.layers[0].q.weight.abs().mean())

        swa.evaluate_and_gate(m, _probe)
        require(all(seen_shadow_sync) and len(seen_shadow_sync) == 3, "TriSWA probe saw stale BF16Shadow")
        require(torch.equal(m._bf16_shadow["layers.0.q.weight"], m.layers[0].q.weight.to(torch.bfloat16)),
                "TriSWA restore left stale BF16Shadow")
        m.clear_bf16_shadow()
        require(not m._bf16_shadow, "clear_bf16_shadow did not clear registry")
        results[f"transpose_{int(use_t)}"] = dict(fwd_err=fwd_err, grad_err=grad_err,
                                                  ptrs_invariant=True, shadows=expected_shadows)
    return dict(zero_state_dict_pollution=True, swa_sync_verified=True, **results)


def pass4_custom_op_meta_compile():
    """Verify FakeTensor meta trace & fullgraph torch.compile across all 4 kora custom_ops."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    import train_510m_blackwell as tb
    from model_510m import _ShadowCast

    require(ops._HAS_CUSTOM_OP, "torch.library.custom_op unavailable")
    # 1. FakeTensorMode meta trace for forward & backward of all 4 custom_op pairs
    with FakeTensorMode():
        fx = torch.empty(2, 8, 2, 64, dtype=torch.float32)
        fpw = torch.empty(4, 128, dtype=torch.float32)
        frw = torch.empty(64, dtype=torch.float32)
        fy, fp, fw0, fw1, fa, finv_hc, finv_rms = torch.ops.kora.hc_read_rms_fwd(
            fx, fpw, frw, 1e-5, True, True
        )
        require(fy.shape == (2, 8, 64) and fy.dtype == torch.bfloat16, "Fake hc_read_rms_fwd shape/dtype")
        fdx, fdpw, fdrw = torch.ops.kora.hc_read_rms_bwd(
            fx, fpw, frw, fp, fa, fw0, fw1, finv_hc, finv_rms, fy, fp, fw0, fw1, True
        )
        require(fdx.shape == fx.shape and fdpw.shape == fpw.shape and fdrw.shape == frw.shape,
                "Fake hc_read_rms_bwd shapes")

        fw_y = torch.ops.kora.hc_write_fwd(fx, fp, fw0, fw1, fy)
        require(fw_y.shape == fx.shape and fw_y.dtype == torch.float32, "Fake hc_write_fwd")
        fw_grads = torch.ops.kora.hc_write_bwd(fx, fp, fw0, fw1, fy, fw_y)
        require(fw_grads[0].shape == fx.shape and fw_grads[4].dtype == torch.bfloat16, "Fake hc_write_bwd")

        fcw = torch.empty(4, 64, dtype=torch.float32)
        frel = torch.empty(2, 8, dtype=torch.int64)
        fcy = torch.ops.kora.canon_conv_fwd(fy, fcw, frel)
        require(fcy.shape == fy.shape and fcy.dtype == torch.bfloat16, "Fake canon_conv_fwd")
        fcdx, fcdw = torch.ops.kora.canon_conv_bwd(fy, fcw, frel, fcy)
        require(fcdx.shape == fy.shape and fcdw.shape == fcw.shape, "Fake canon_conv_bwd")

        frows = torch.empty(16, 64, dtype=torch.bfloat16)
        fcnt = torch.empty(4, dtype=torch.int32)
        for pre_t in (False, True):
            fup = torch.empty((4, 64, 32) if pre_t else (4, 32, 64), dtype=torch.bfloat16)
            fdn = torch.empty((4, 32, 64) if pre_t else (4, 64, 32), dtype=torch.bfloat16)
            fout, fh, fends = torch.ops.kora.grouped_relu2_fwd(frows, fcnt, fup, fdn, pre_t)
            require(fout.shape == (16, 64) and fh.shape == (16, 32) and fends.dtype == torch.int32,
                    "Fake grouped_relu2_fwd")
            fg_r, fg_u, fg_d = torch.ops.kora.grouped_relu2_bwd(
                frows, fcnt, fup, fdn, fh, fends, fout, pre_t
            )
            require(fg_r.shape == frows.shape and fg_u.shape == fup.shape and fg_d.shape == fdn.shape,
                    "Fake grouped_relu2_bwd")

    # 2. Fullgraph torch.compile (aot_eager) combining all 4 custom_ops + _ShadowCast
    seed_everything(4043, CPU)
    b, t, d, e, w = 2, 6, 32, 4, 24

    def _fused_block_smoke(x, pw, rw, cw, rel, lin_m, lin_s, up_m, up_s, dn_m, dn_s, counts):
        pre_h, ctrl = ops.triton_hc_read_rms(x, pw, rw, eps=1e-5, out_bf16=False, bf16_proj=False)
        z = ops.triton_canon_conv(pre_h, cw, rel)
        w_lin = _ShadowCast.apply(lin_m, lin_s, False)
        proj = F.linear(z.to(torch.bfloat16), w_lin).float()
        x2 = ops.triton_hc_write(x, ctrl, proj)
        rows = z.flatten(0, 1).to(torch.bfloat16)
        up_w = _ShadowCast.apply(up_m, up_s, True)
        dn_w = _ShadowCast.apply(dn_m, dn_s, True)
        g_out, _, _ = torch.ops.kora.grouped_relu2_fwd(rows, counts, up_w, dn_w, True)
        return x2 + g_out.float().view(b, t, 1, d)

    x_in = torch.randn(b, t, 2, d, dtype=torch.float32)
    pw_in = torch.randn(4, 2 * d) * 0.05
    rw_in = torch.ones(d) + 0.1 * torch.randn(d)
    cw_in = torch.randn(4, d) * 0.1
    rel_in = torch.arange(t).repeat(b, 1)
    lin_m = torch.randn(d, d) * 0.1
    lin_s = lin_m.to(torch.bfloat16).contiguous()
    up_m = torch.randn(e, w, d) * 0.1
    up_s = up_m.transpose(1, 2).to(torch.bfloat16).contiguous()
    dn_m = torch.randn(e, d, w) * 0.1
    dn_s = dn_m.transpose(1, 2).to(torch.bfloat16).contiguous()
    counts_in = torch.tensor([3, 0, 5, 4], dtype=torch.int32)

    eager_params = [t_.clone().requires_grad_(True) for t_ in (x_in, pw_in, rw_in, cw_in, lin_m, up_m, dn_m)]
    comp_params = [t_.clone().requires_grad_(True) for t_ in (x_in, pw_in, rw_in, cw_in, lin_m, up_m, dn_m)]

    y_eager = _fused_block_smoke(
        eager_params[0], eager_params[1], eager_params[2], eager_params[3], rel_in,
        eager_params[4], lin_s, eager_params[5], up_s, eager_params[6], dn_s, counts_in,
    )
    y_eager.square().mean().backward()

    compiled_fn = torch.compile(_fused_block_smoke, backend="aot_eager", fullgraph=True)
    y_comp = compiled_fn(
        comp_params[0], comp_params[1], comp_params[2], comp_params[3], rel_in,
        comp_params[4], lin_s, comp_params[5], up_s, comp_params[6], dn_s, counts_in,
    )
    y_comp.square().mean().backward()

    fwd_diff = diff(y_eager, y_comp)
    bwd_diff = max(diff(a.grad, b_.grad) for a, b_ in zip(eager_params, comp_params, strict=True))
    require(fwd_diff < 1e-6 and bwd_diff < 1e-6, f"Compiled custom_op drift: {(fwd_diff, bwd_diff)}")

    # 3. Verify --ce-chunk CLI flag & preserved Config510M chunk_tokens invariant
    ns_default = tb.arguments(["--dry-run-budget"])
    ns_explicit = tb.arguments(["--dry-run-budget", "--ce-chunk", "8192"])
    require(ns_default.ce_chunk == 0 and ns_explicit.ce_chunk == 8192, "--ce-chunk parsing failed")
    require(Config510M().chunk_tokens == 4096, "Config510M.chunk_tokens invariant drifted")
    return dict(fake_tensor_ops_traced=8, fullgraph_compile_zero_breaks=True,
                compiled_fwd_diff=fwd_diff, compiled_bwd_diff=bwd_diff,
                ce_chunk_cli_verified=True)


def pass5_depth_route():
    """Verify fused DepthRoute (K=1..5), custom_op FakeTensor/compile parity, and direct backout."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from model_510m import DepthRoute, EPS

    seed_everything(5051, CPU)
    worst_fwd = 0.0
    worst_bwd = 0.0

    # 1. Exact forward + backward grad parity across K=1..5 and non-power-of-two D
    from types import SimpleNamespace
    for d in (13, 64):
        b, t = 2, 7
        h0 = torch.randn(b, t, d)
        dy = torch.randn(b, t, d) * 0.05
        route = DepthRoute(SimpleNamespace(d=d, kv=2))
        ancs0 = [F.rms_norm(torch.randn(b, t, d), (d,), eps=EPS) for _ in range(5)]
        for k in (1, 2, 3, 4, 5):
            h_f = h0.clone().requires_grad_(True)
            q_f = route.query.detach().clone().requires_grad_(True)
            id_f = route.identity_logit.detach().clone().requires_grad_(True)
            a_f = [a.clone().requires_grad_(True) for a in ancs0[:k]]
            y_f = ops.triton_depth_route(h_f, a_f, q_f, id_f, eps=EPS)
            g_f = torch.autograd.grad(y_f, (h_f, q_f, id_f, *a_f), dy)

            h_r = h0.clone().requires_grad_(True)
            q_r = route.query.detach().clone().requires_grad_(True)
            id_r = route.identity_logit.detach().clone().requires_grad_(True)
            a_r = [a.clone().requires_grad_(True) for a in ancs0[:k]]
            r_mod = DepthRoute(SimpleNamespace(d=d, kv=2))
            with torch.no_grad():
                r_mod.query.copy_(q_r)
                r_mod.identity_logit.copy_(id_r)
            y_r = r_mod(h_r, torch.stack(a_r, -2))
            g_r = torch.autograd.grad(y_r, (h_r, r_mod.query, r_mod.identity_logit, *a_r), dy)

            worst_fwd = max(worst_fwd, diff(y_f, y_r))
            for gf, gr in zip(g_f, g_r, strict=True):
                worst_bwd = max(worst_bwd, diff(gf, gr))

    # 2. FakeTensorMode meta trace for K=1..5 (and distinct output objects)
    with FakeTensorMode():
        fh = torch.empty(2, 8, 64, dtype=torch.float32)
        fq = torch.empty(64, dtype=torch.float32)
        fid = torch.empty((), dtype=torch.float32)
        fas = [torch.empty(2, 8, 64, dtype=torch.float32) for _ in range(5)]
        for k in (1, 2, 3, 4, 5):
            a_args = [fas[m] if m < k else fas[0] for m in range(5)]
            fy, fw, fsc = torch.ops.kora.depth_route_fwd(fh, fq, fid, k, *a_args, EPS)
            require(fy.shape == fh.shape and fw.shape == (16, k + 1) and fsc.shape == (16,),
                    f"Fake depth_route_fwd mismatch for k={k}")
            fgs = torch.ops.kora.depth_route_bwd(fh, fq, fid, k, *a_args, fw, fsc, fy)
            require(fgs[0].shape == fh.shape and fgs[1].shape == fq.shape and fgs[2].shape == fid.shape,
                    f"Fake depth_route_bwd core shape mismatch for k={k}")
            require(len({id(t) for t in fgs}) == len(fgs), "depth_route_bwd returned aliased tensors")
            for m in range(5):
                expected_shape = fh.shape if m < k else (0,)
                require(fgs[3 + m].shape == expected_shape, f"Fake da{m} shape mismatch for k={k}")

    # 3. Fullgraph torch.compile (aot_eager) across K=1..5 and 3 shapes (1K/2K/4K analog) with 0 warnings
    def _dr_k1(h, q, id_l, a0):
        return ops.triton_depth_route(h, (a0,), q, id_l, eps=EPS)

    def _dr_k2(h, q, id_l, a0, a1):
        return ops.triton_depth_route(h, (a0, a1), q, id_l, eps=EPS)

    def _dr_k3(h, q, id_l, a0, a1, a2):
        return ops.triton_depth_route(h, (a0, a1, a2), q, id_l, eps=EPS)

    def _dr_k4(h, q, id_l, a0, a1, a2, a3):
        return ops.triton_depth_route(h, (a0, a1, a2, a3), q, id_l, eps=EPS)

    def _dr_k5(h, q, id_l, a0, a1, a2, a3, a4):
        return ops.triton_depth_route(h, (a0, a1, a2, a3, a4), q, id_l, eps=EPS)

    compiled_by_k = {
        k: torch.compile(fn, backend="aot_eager", fullgraph=True)
        for k, fn in ((1, _dr_k1), (2, _dr_k2), (3, _dr_k3), (4, _dr_k4), (5, _dr_k5))
    }
    comp_fwd_err = 0.0
    comp_bwd_err = 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for b, t in ((8, 4), (4, 8), (2, 16)):
            d = 32
            h0 = torch.randn(b, t, d)
            q0 = torch.randn(d) * 0.1
            id0 = torch.tensor(2.2)
            a0s = [F.rms_norm(torch.randn(b, t, d), (d,), eps=EPS) for _ in range(5)]
            for k in (1, 2, 3, 4, 5):
                e_t = [x.clone().requires_grad_(True) for x in (h0, q0, id0, *a0s[:k])]
                c_t = [x.clone().requires_grad_(True) for x in (h0, q0, id0, *a0s[:k])]
                ye = ops.triton_depth_route(e_t[0], e_t[3:], e_t[1], e_t[2], eps=EPS)
                yc = compiled_by_k[k](c_t[0], c_t[1], c_t[2], *c_t[3:])
                dy_c = torch.randn_like(ye) * 0.05
                ge = torch.autograd.grad(ye, e_t, dy_c)
                gc = torch.autograd.grad(yc, c_t, dy_c)
                comp_fwd_err = max(comp_fwd_err, diff(ye, yc))
                comp_bwd_err = max(comp_bwd_err, *(diff(a, b_) for a, b_ in zip(ge, gc, strict=True)))
    recompile_warns = [str(w.message) for w in caught if "recompile_limit" in str(w.message)]
    require(not recompile_warns, f"Dynamo recompile_limit warning: {recompile_warns}")

    # 4. Direct backout parity vs stacked anchor_bank backout
    streams = torch.randn(2, 6, 2, 32, requires_grad=True)
    ancs = [F.rms_norm(torch.randn(2, 6, 32), (32,), eps=EPS).requires_grad_() for _ in range(5)]
    beta = torch.tensor(0.6, requires_grad=True)
    lam = (torch.randn(3) * 0.2).requires_grad_()
    fw = (torch.ones(32) + 0.1 * torch.randn(32)).requires_grad_()
    x0, x1 = streams.unbind(-2)
    h_b = beta * x0 + (1.0 - beta) * x1
    rho = (h_b.square().mean(-1, keepdim=True) + EPS).sqrt()
    bank = torch.stack(ancs, -2)
    y_bank = F.rms_norm((h_b - rho * (lam[:, None] * bank[..., 1:4, :]).sum(-2)).float(), (32,), fw.float(), EPS)
    y_dir = F.rms_norm((h_b - rho * (lam[0] * ancs[1] + lam[1] * ancs[2] + lam[2] * ancs[3])).float(), (32,), fw.float(), EPS)
    g_out = torch.randn_like(y_bank)
    gb = torch.autograd.grad(y_bank, (streams, ancs[1], ancs[2], ancs[3], beta, lam, fw), g_out, retain_graph=True)
    gd = torch.autograd.grad(y_dir, (streams, ancs[1], ancs[2], ancs[3], beta, lam, fw), g_out)
    backout_err = max(diff(y_bank, y_dir), *(diff(a, b_) for a, b_ in zip(gb, gd, strict=True)))
    require(max(worst_fwd, worst_bwd, comp_fwd_err, comp_bwd_err, backout_err) < 1e-5,
            f"pass5_depth_route drift: {(worst_fwd, worst_bwd, comp_fwd_err, comp_bwd_err, backout_err)}")
    return dict(max_fwd_diff=worst_fwd, max_bwd_diff=worst_bwd,
                compiled_fwd_diff=comp_fwd_err, compiled_bwd_diff=comp_bwd_err,
                backout_direct_diff=backout_err, k_values=[1, 2, 3, 4, 5],
                recompile_warnings=0)


def pass5_hc_write_read_rms():
    """Verify fused triton_hc_write_read_rms parity, FakeTensor/compile trace, and fused PartW."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from _kernel_cpu import _TorchTiles

    seed_everything(5052, CPU)
    worst_fwd = 0.0
    worst_bwd = 0.0
    for d in (13, 64, 768):
        x0 = torch.randn(2, 5, 2, d, dtype=torch.float32)
        p0_0 = torch.sigmoid(torch.randn(2, 5, 1))
        w00_0 = 2.0 * torch.sigmoid(torch.randn(2, 5, 1))
        w01_0 = 2.0 * torch.sigmoid(torch.randn(2, 5, 1))
        hc1_0 = torch.randn(4, 2 * d) * 0.05
        rw1_0 = torch.ones(d) + 0.1 * torch.randn(d)
        dy_xm = torch.randn_like(x0) * 0.05
        dp1_g, dw10_g, dw11_g = (torch.randn(2, 5, 1) * 0.05 for _ in range(3))

        for bf16_proj in (False, True):
            for out_bf16 in (False, True):
                d_dtype = torch.bfloat16 if out_bf16 else torch.float32
                delta0_0 = torch.randn(2, 5, d, dtype=d_dtype)
                dy_ph = torch.randn(2, 5, d, dtype=d_dtype) * 0.05

                f_in = [t.clone().requires_grad_(True) for t in (x0, p0_0, w00_0, w01_0, delta0_0, hc1_0, rw1_0)]
                r_in = [t.clone().requires_grad_(True) for t in (x0, p0_0, w00_0, w01_0, delta0_0, hc1_0, rw1_0)]

                xm_f, ph_f, (p1_f, w10_f, w11_f) = ops.triton_hc_write_read_rms(
                    f_in[0], (f_in[1], f_in[2], f_in[3]), f_in[4], f_in[5], f_in[6],
                    eps=1e-5, out_bf16=out_bf16, bf16_proj=bf16_proj,
                )
                gf = torch.autograd.grad(
                    (xm_f, ph_f, p1_f, w10_f, w11_f), f_in, (dy_xm, dy_ph, dp1_g, dw10_g, dw11_g)
                )

                xm_r = ops.triton_hc_write(r_in[0], (r_in[1], r_in[2], r_in[3]), r_in[4])
                ph_r, (p1_r, w10_r, w11_r) = ops.triton_hc_read_rms(
                    xm_r, r_in[5], r_in[6], eps=1e-5, out_bf16=out_bf16, bf16_proj=bf16_proj,
                )
                gr = torch.autograd.grad(
                    (xm_r, ph_r, p1_r, w10_r, w11_r), r_in, (dy_xm, dy_ph, dp1_g, dw10_g, dw11_g)
                )
                require(ph_f.dtype == ph_r.dtype and xm_f.dtype == xm_r.dtype, "Output dtype mismatch")
                worst_fwd = max(worst_fwd, diff(xm_f, xm_r), diff(ph_f, ph_r),
                                diff(p1_f, p1_r), diff(w10_f, w10_r), diff(w11_f, w11_r))
                worst_bwd = max(worst_bwd, *(diff(a, b) for a, b in zip(gf, gr, strict=True)))

        # Partial-grad edge case (only post_h differentiated, dy_x_mid=None, dp1=dw10=dw11=None)
        f_p = [t.clone().requires_grad_(True) for t in (x0, p0_0, w00_0, w01_0, torch.randn(2, 5, d), hc1_0, rw1_0)]
        r_p = [t.detach().clone().requires_grad_(True) for t in f_p]
        _, ph_fp, _ = ops.triton_hc_write_read_rms(
            f_p[0], (f_p[1], f_p[2], f_p[3]), f_p[4], f_p[5], f_p[6], eps=1e-5, out_bf16=False, bf16_proj=False,
        )
        xm_rp = ops.triton_hc_write(r_p[0], (r_p[1], r_p[2], r_p[3]), r_p[4])
        ph_rp, _ = ops.triton_hc_read_rms(xm_rp, r_p[5], r_p[6], eps=1e-5, out_bf16=False, bf16_proj=False)
        dy_p = torch.randn_like(ph_fp) * 0.05
        gfp = torch.autograd.grad(ph_fp, f_p, dy_p)
        grp = torch.autograd.grad(ph_rp, r_p, dy_p)
        worst_bwd = max(worst_bwd, *(diff(a, b) for a, b in zip(gfp, grp, strict=True)))

    # FakeTensorMode trace + fullgraph compile combining hc_read_rms -> hc_write_read_rms -> hc_write
    with FakeTensorMode():
        fx = torch.empty(2, 8, 2, 64, dtype=torch.float32)
        fp0 = torch.empty(2, 8, 1, dtype=torch.float32)
        fd0 = torch.empty(2, 8, 64, dtype=torch.bfloat16)
        fpw = torch.empty(4, 128, dtype=torch.float32)
        frw = torch.empty(64, dtype=torch.float32)
        f_out = torch.ops.kora.hc_write_read_rms_fwd(fx, fp0, fp0, fp0, fd0, fpw, frw, 1e-5, True, True)
        require(f_out[0].shape == fx.shape and f_out[1].shape == (2, 8, 64) and f_out[1].dtype == torch.bfloat16,
                "Fake hc_write_read_rms_fwd mismatch")
        f_bg = torch.ops.kora.hc_write_read_rms_bwd(
            fx, fp0, fp0, fp0, fd0, fpw, frw, f_out[0], f_out[2], f_out[5], f_out[3], f_out[4],
            f_out[6], f_out[7], fx, f_out[1], fp0, fp0, fp0, True,
        )
        require(f_bg[0].shape == fx.shape and f_bg[4].dtype == torch.bfloat16
                and f_bg[5].shape == fpw.shape and f_bg[6].shape == frw.shape,
                "Fake hc_write_read_rms_bwd mismatch")

    def _chain(x, hc0_w, pre_w, c0_w, hc1_w, post_w, c1_w, rel):
        pre_h, ctrl0 = ops.triton_hc_read_rms(x, hc0_w, pre_w, eps=1e-5, out_bf16=False, bf16_proj=False)
        z0 = ops.triton_canon_conv(pre_h, c0_w, rel)
        x_mid, post_h, ctrl1 = ops.triton_hc_write_read_rms(
            x, ctrl0, z0, hc1_w, post_w, eps=1e-5, out_bf16=False, bf16_proj=False
        )
        z1 = ops.triton_canon_conv(post_h, c1_w, rel)
        return ops.triton_hc_write(x_mid, ctrl1, z1)

    c_args = [
        torch.randn(2, 6, 2, 32), torch.randn(4, 64) * 0.05, torch.ones(32),
        torch.randn(4, 32) * 0.1, torch.randn(4, 64) * 0.05, torch.ones(32), torch.randn(4, 32) * 0.1,
    ]
    rel_c = torch.arange(6).repeat(2, 1)
    e_p = [t.clone().requires_grad_(True) for t in c_args]
    k_p = [t.clone().requires_grad_(True) for t in c_args]
    ye = _chain(*e_p, rel_c)
    ye.square().mean().backward()
    compiled_chain = torch.compile(_chain, backend="aot_eager", fullgraph=True)
    yk = compiled_chain(*k_p, rel_c)
    yk.square().mean().backward()
    comp_err = max(diff(ye, yk), *(diff(a.grad, b.grad) for a, b in zip(e_p, k_p, strict=True)))

    # Verify fused PartW in _hc_read_rms_bwd matches separate _hc_proj_grad kernel on _TorchTiles
    tl = _TorchTiles()
    n_t, d_t, blk_t, bm_t = 9, 37, 64, 4
    xt = torch.randn(n_t, 2, d_t)
    wt = torch.randn(4, 2 * d_t) * 0.05
    rwt = torch.ones(d_t) + 0.1 * torch.randn(d_t)
    proj_grad_err = 0.0
    for bf16_p in (False, True):
        yt = torch.empty(n_t, d_t)
        pt, at, w0t, w1t = (torch.empty(n_t, 1) for _ in range(4))
        ih, ir = torch.empty(n_t), torch.empty(n_t)
        tl.run("_hc_read_rms_fwd", (n_t,), xt, wt, rwt, yt, pt, at, w0t, w1t, ih, ir,
               d_t, blk_t, 1e-5, bf16_p)
        gyt = torch.randn_like(yt) * 0.02
        dpt, dw0t, dw1t = (torch.randn(n_t, 1) * 0.02 for _ in range(3))
        dxt = torch.empty_like(xt)
        dl_f = torch.empty(4, n_t)
        prw = torch.empty(tl.cdiv(n_t, bm_t), d_t)
        tl.run("_hc_read_rms_bwd", (tl.cdiv(n_t, bm_t),), xt, wt, rwt, pt, at, w0t, w1t, ih, ir,
               gyt, dpt, dw0t, dw1t, dxt, dl_f, prw, n_t, d_t, blk_t, bm_t, bf16_p)
        pw_fused = torch.empty(tl.cdiv(n_t, 4), 4, 2 * d_t)
        tl.run("_hc_proj_grad", (len(pw_fused), tl.cdiv(2 * d_t, 64)), xt, ih, dl_f, pw_fused,
               n_t, 2 * d_t, 4, 64, bf16_p)
        # Recompute dl via _hc_read_bwd + _hc_proj_grad on exact RMSNorm dh
        h_v = at * xt[:, 0] + (1.0 - at) * xt[:, 1]
        hh_v = h_v * ir[:, None]
        d_hh = gyt * rwt
        dh_v = ir[:, None] * (d_hh - hh_v * (hh_v * d_hh).mean(-1, keepdim=True))
        ctrl_v = torch.stack((pt, at, w0t, w1t))
        dx_sep, dl_sep = torch.empty_like(xt), torch.empty(4, n_t)
        tl.run("_hc_read_bwd", (n_t,), xt, wt, ctrl_v, ih, dh_v.contiguous(), dpt, dw0t, dw1t,
               dx_sep, dl_sep, n_t, d_t, blk_t, bf16_p)
        pw_sep = torch.empty(tl.cdiv(n_t, 4), 4, 2 * d_t)
        tl.run("_hc_proj_grad", (len(pw_sep), tl.cdiv(2 * d_t, 64)), xt, ih, dl_sep, pw_sep,
               n_t, 2 * d_t, 4, 64, bf16_p)
        dw_f = pw_fused.sum(0).bfloat16().float() if bf16_p else pw_fused.sum(0)
        dw_s = pw_sep.sum(0).bfloat16().float() if bf16_p else pw_sep.sum(0)
        proj_grad_err = max(proj_grad_err, diff(dw_f, dw_s), diff(dxt, dx_sep))

    require(max(worst_fwd, worst_bwd, comp_err, proj_grad_err) < 1e-5,
            f"pass5_hc_write_read_rms drift: {(worst_fwd, worst_bwd, comp_err, proj_grad_err)}")
    return dict(max_fwd_diff=worst_fwd, max_bwd_diff=worst_bwd,
                compiled_chain_diff=comp_err, fused_proj_grad_diff=proj_grad_err,
                fullgraph_zero_breaks=True)


def pass5_semantic_4key():
    """Verify exact 4-key differentiated Semantic forward, all 12 grads, and zero [H,N,S] saves."""
    from model_510m import Semantic, SharedSemBank, _semantic_body_4key

    seed_everything(5053, CPU)
    cfg = replace(mini_510m(), sem_heads=4, sem_side=64, sem_key=32, sem_value=16, d=64)
    worst_fwd = 0.0
    worst_grad = 0.0
    max_saved_dense = 0

    for collect_sig in (False, True):
        sem_ref = Semantic(cfg)
        bank_ref = SharedSemBank(cfg)
        with torch.no_grad():
            sem_ref.b1.normal_(0.0, 0.05)
            sem_ref.b2.normal_(0.0, 0.05)
        sem_new = copy.deepcopy(sem_ref)
        bank_new = copy.deepcopy(bank_ref)

        b, t = 2, 13
        n = b * t
        h_ref = torch.randn(b, t, cfg.d, requires_grad=True)
        h_new = h_ref.detach().clone().requires_grad_(True)
        valid = torch.ones(b, t, dtype=torch.bool)
        valid[0, 0] = False

        out_r, cnt_r, gate_r, a_r, sq_r = sem_ref(h_ref, bank_ref, valid, collect_sig)

        saved_shapes = []

        def _pack(tensor):
            saved_shapes.append(tuple(tensor.shape))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t_: t_):
            out_n, cnt_n, gate_n, a_n, sq_n = _semantic_body_4key(
                h_new, valid, sem_new.pre.weight, sem_new.query.weight, sem_new.log_tau,
                sem_new.read.weight, sem_new.out.weight, None,
                sem_new.gate.weight, sem_new.gate.bias, sem_new.b1, sem_new.b2, sem_new.offset,
                bank_new.k1, bank_new.k2, bank_new.u, bank_new.values.weight,
                cfg.sem_heads, cfg.sem_side, cfg.sem_key, cfg.sem_lambda,
                collect_sig, False, False,
            )
        dense_saved = [s for s in saved_shapes if s == (cfg.sem_heads, n, cfg.sem_side)]
        max_saved_dense = max(max_saved_dense, len(dense_saved))
        require(not dense_saved, f"4-key Semantic saved dense [H,N,S] tensor: {dense_saved}")

        require(torch.equal(cnt_r, cnt_n), "4-key Semantic routing counts diverged")
        worst_fwd = max(worst_fwd, diff(out_r, out_n), diff(gate_r, gate_n), diff(a_r, a_n))
        if collect_sig:
            worst_fwd = max(worst_fwd, diff(sq_r, sq_n))

        g_out = torch.randn_like(out_r) * 0.1
        loss_r = (out_r * g_out).sum()
        loss_n = (out_n * g_out).sum()
        if collect_sig:
            g_sq = torch.randn_like(sq_r) * 0.05
            loss_r = loss_r + (sq_r * g_sq).sum()
            loss_n = loss_n + (sq_n * g_sq).sum()

        params_r = (
            h_ref, sem_ref.pre.weight, sem_ref.query.weight, sem_ref.log_tau,
            sem_ref.read.weight, sem_ref.out.weight, sem_ref.gate.weight, sem_ref.gate.bias,
            bank_ref.k1, bank_ref.k2, bank_ref.u, bank_ref.values.weight,
        )
        params_n = (
            h_new, sem_new.pre.weight, sem_new.query.weight, sem_new.log_tau,
            sem_new.read.weight, sem_new.out.weight, sem_new.gate.weight, sem_new.gate.bias,
            bank_new.k1, bank_new.k2, bank_new.u, bank_new.values.weight,
        )
        grads_r = torch.autograd.grad(loss_r, params_r)
        grads_n = torch.autograd.grad(loss_n, params_n)
        for idx, (gr, gn) in enumerate(zip(grads_r, grads_n, strict=True)):
            worst_grad = max(worst_grad, diff(gr, gn))
            require(diff(gr, gn) < 1e-5, f"4-key Semantic grad[{idx}] mismatch (collect_sig={collect_sig})")

    # Verify fullgraph torch.compile (aot_eager) on _semantic_body_4key
    sem_c = Semantic(cfg)
    bank_c = SharedSemBank(cfg)
    h_c = torch.randn(2, 13, cfg.d, requires_grad=True)
    v_c = torch.ones(2, 13, dtype=torch.bool)
    fn_c = torch.compile(
        lambda h_, v_, pw, qw, lt, rw, ow, gw, gb, b1, b2, off, k1, k2, u, vw: _semantic_body_4key(
            h_, v_, pw, qw, lt, rw, ow, None, gw, gb, b1, b2, off, k1, k2, u, vw,
            cfg.sem_heads, cfg.sem_side, cfg.sem_key, cfg.sem_lambda, True, False, False,
        ),
        backend="aot_eager", fullgraph=True,
    )
    oc, _, _, _, sqc = fn_c(
        h_c, v_c, sem_c.pre.weight, sem_c.query.weight, sem_c.log_tau,
        sem_c.read.weight, sem_c.out.weight, sem_c.gate.weight, sem_c.gate.bias,
        sem_c.b1, sem_c.b2, sem_c.offset, bank_c.k1, bank_c.k2, bank_c.u, bank_c.values.weight,
    )
    (oc.square().mean() + sqc.square().mean()).backward()
    require(h_c.grad is not None and bank_c.u.grad is not None and torch.isfinite(bank_c.u.grad).all(),
            "Compiled 4-key Semantic backward failed")
    require(worst_fwd < 1e-5 and worst_grad < 1e-5, f"4-key Semantic drift: {(worst_fwd, worst_grad)}")
    return dict(max_fwd_diff=worst_fwd, max_grad_diff=worst_grad, checked_grads=12,
                saved_dense_tensors=max_saved_dense, fullgraph_zero_breaks=True)


def pass5_sinkhorn_transpose_prefetch(root):
    """Verify tiled Sinkhorn ping-pong, coalesced BF16 transpose-cast, and deterministic prefetch."""
    from _kernel_cpu import _TorchTiles

    seed_everything(5054, CPU)
    tl = _TorchTiles()

    # 1. Full multi-iteration tiled Sinkhorn parity vs reference.balance_direction
    sink_err = 0.0
    for m, n in ((137, 16), (95, 67)):
        z = torch.randn(m, n)
        z[0] = 0.0
        z[:, 1] = 0.0
        ref_dir = reference.balance_direction(z)
        zf = z.float()
        rho = torch.linalg.vector_norm(zf, dim=1, keepdim=True)
        keep = rho > reference.BALANCE_TAU * rho.mean()
        eps = reference.BALANCE_EPS
        u = (zf.masked_fill(~keep, 0.0) / (rho + eps)).contiguous()
        buf = torch.empty_like(u)
        bm_col = 512 if m >= 512 else 256
        bn_col = 16 if n <= 16 else 32
        part = u.new_empty((tl.cdiv(m, bm_col), n))
        block = 1 << (n - 1).bit_length()
        bm_row = 64 if n <= 64 else 16
        for _ in range(reference.BALANCE_K // 2):
            tl.run("_sink_columns", (part.size(0), tl.cdiv(n, bn_col)), u, part, m, n, bm_col, bn_col)
            norms = part.sum(0).sqrt()
            tl.run("_sink_rows", (tl.cdiv(m, bm_row),), u, norms, buf, m, n, bm_row, block, eps)
            u, buf = buf, u
        got_dir = u * math.sqrt(n)
        sink_err = max(sink_err, diff(got_dir, ref_dir))
    require(sink_err < 1e-5, f"Tiled Sinkhorn direction drift: {sink_err}")

    # 2. triton_transpose_cast_bf16 CPU & kernel parity + fixed-address in-place refresh
    src = torch.randn(6, 53, 71, dtype=torch.float32)
    dst = torch.empty(6, 71, 53, dtype=torch.bfloat16)
    ptr_before = dst.data_ptr()
    out = ops.triton_transpose_cast_bf16(src, dst)
    require(out is dst and dst.data_ptr() == ptr_before, "triton_transpose_cast_bf16 reallocated dst")
    require(torch.equal(dst, src.transpose(1, 2).to(torch.bfloat16)), "triton_transpose_cast_bf16 value mismatch")
    dst_k = torch.empty_like(dst)
    tl.run("_transpose_cast_bf16", (tl.cdiv(53, 32), tl.cdiv(71, 32), 6), src, dst_k, 6, 53, 71, 32, 32)
    require(torch.equal(dst_k, dst), "_transpose_cast_bf16 tile kernel mismatch")

    # 3. TrainingEngine overlapped prefetch bit-exact parity, checkpoint/resume, and EOF safety
    path = root / "prefetch_parity"
    fixture(path, seed=5054, shards=4, docs=12, masked=True)

    def _make_engine(prefetch_flag, *, seed=4829, total_steps=4):
        seed_everything(seed, CPU)
        cfg = mini_510m(enable_mtp=True, sigreg="e2", v30_dynamics=True)
        model = Kora510M(cfg)
        stream = PackedStream(path, seed=seed, vocab=128, window_docs=7)
        opt = Optim510M(model, Schedule(total_steps, 64, v30_dynamics=True))
        return TrainingEngine(model, opt, stream, Curriculum(total_steps, 64, (8, 16, 32)),
                              2, prefetch=prefetch_flag)

    ref_eng = _make_engine(False)
    require(not ref_eng.prefetch_enabled, "Prefetch=False ignored")
    ref_traj = []
    ref_streams = []
    try:
        for _ in range(4):
            ref_traj.append(ref_eng.step())
            ref_streams.append(copy.deepcopy(ref_eng.stream.state_dict()))
        ref_weights = copy.deepcopy(ref_eng.model.state_dict())
        ref_optim = copy.deepcopy(ref_eng.opt.state_dict())
        ref_next = ref_eng.stream.next_batch(2, 32)
    finally:
        ref_eng.close()
        ref_eng.stream.source.close()

    pre_eng = _make_engine(True)
    require(pre_eng.prefetch_enabled, "Prefetch=True ignored")
    try:
        for idx in range(4):
            p_u = pre_eng.step()
            r_u = ref_traj[idx]
            exact(r_u.metrics, p_u.metrics, "prefetch_metrics")
            exact(r_u.norms, p_u.norms, "prefetch_norms")
            exact(r_u.counts, p_u.counts, "prefetch_counts")
            exact(ref_streams[idx], pre_eng.stream.state_dict(), "prefetch_stream_state")
        exact(ref_weights, pre_eng.model.state_dict(), "prefetch_weights")
        exact(ref_optim, pre_eng.opt.state_dict(), "prefetch_optim")
        exact(ref_next, pre_eng.stream.next_batch(2, 32), "prefetch_following_batch")
    finally:
        pre_eng.close()
        pre_eng.stream.source.close()

    # Mid-run checkpoint save at step 2 & resume with prefetch=True matches uninterrupted run bit-for-bit
    store = Checkpoints(path / "ckpt_prefetch")
    contract = dict(prefetch_test=True, seed=4829)
    short_pre = _make_engine(True)
    try:
        short_pre.step()
        short_pre.step()
        store.save(short_pre.model, short_pre.opt, short_pre.stream, contract)
    finally:
        short_pre.close()
        short_pre.stream.source.close()
    resumed = _make_engine(True, seed=999)
    try:
        store.restore(resumed.model, resumed.opt, resumed.stream, contract)
        res_tail = [resumed.step() for _ in range(2)]
        exact(ref_weights, resumed.model.state_dict(), "prefetch_resume_weights")
        exact(ref_optim, resumed.opt.state_dict(), "prefetch_resume_optim")
        exact(ref_streams[-1], resumed.stream.state_dict(), "prefetch_resume_stream")
        for a, b in zip(ref_traj[2:], res_tail, strict=True):
            exact(a.metrics, b.metrics, "prefetch_resume_metrics")
    finally:
        resumed.close()
        resumed.stream.source.close()

    # EOF test: tiny 1-shard corpus with exactly 1 batch (64 tokens) -> step 1 succeeds, step 2 raises StopIteration
    eof_dir = root / "prefetch_eof"
    eof_dir.mkdir()
    raw_eof = []
    for _ in range(8):
        raw_eof.extend([BOS, 10, 11, 12, 13, 14, 15, 16, 1])  # 8 docs * 8 pairs = 64 pairs total
    np.asarray(raw_eof, dtype="<u2").tofile(eof_dir / "tiny.bin")
    seed_everything(77, CPU)
    m_eof = Kora510M(mini_510m(enable_mtp=False, sigreg="off", v30_dynamics=False))
    s_eof = PackedStream(eof_dir, seed=77, vocab=128, window_docs=8)
    o_eof = Optim510M(m_eof, Schedule(3, 64, v30_dynamics=False))
    e_eof = TrainingEngine(m_eof, o_eof, s_eof, Curriculum(3, 64, (8, 16, 32)), 2, prefetch=True)
    try:
        u1 = e_eof.step()
        require(u1.step == 1 and s_eof.token_count == 64, "Step 1 before EOF failed")
        before_eof = s_eof.state_dict()
        expect(StopIteration, e_eof.step)
        exact(before_eof, s_eof.state_dict(), "prefetch_eof_rollback")
    finally:
        e_eof.close()
        s_eof.source.close()

    return dict(sinkhorn_tiled_max_abs=sink_err, transpose_cast_bit_exact=True,
                prefetch_bit_exact=True, prefetch_resume_bit_exact=True,
                prefetch_eof_safe=True)


def main():
    report = dict(stage="CPU Stage 0", torch=str(torch.__version__), threads=torch.get_num_threads(),
                  device="cpu + meta", gpu_used=False, colab_cu=0,
                  gpu_qualification="Unexecuted. CUDA Graph capture, hardware parity, speed and VRAM need a G4 run.",
                  checks={})
    require(not torch.cuda.is_initialized() and torch.get_num_threads() == 2, "CPU isolation required")
    with tempfile.TemporaryDirectory(prefix="stage0-", dir=ROOT) as folder:
        root = Path(folder)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor_cache")
        cases = {
            "imports": import_contract, "zero_host_sync_ast": zero_host_sync_ast,
            "meta_census": meta_census, "ownership": bijection,
            "budget": planning, "schedule_343k": schedules, "ffd_stream": lambda: packing(root),
            "production_stream": lambda: production_stream(root), "graph_replay_guard": replay_guard,
            "isolation": lambda: isolation(root), "pointer_autograd": pointer_parity,
            "pass2_cpu_tile_equations": tile_audit, "flash_cpu_tile_equations": flash_tile_audit,
            "pass4_hc_read_rms": pass4_hc_read_rms, "pass4_bf16_shadow": pass4_bf16_shadow,
            "pass4_custom_op_meta_compile": pass4_custom_op_meta_compile,
            "pass5_depth_route": pass5_depth_route,
            "pass5_hc_write_read_rms": pass5_hc_write_read_rms,
            "pass5_semantic_4key": pass5_semantic_4key,
            "pass5_sinkhorn_transpose_prefetch": lambda: pass5_sinkhorn_transpose_prefetch(root),
            "routing": routing, "optimizer_math": optimizer_math,
            "e2_adasemreg": e2_adasemreg, "e3_headmuon_zclip4": e3_headmuon_zclip4,
            "e4_hashguard_d1": e4_hashguard_d1, "e5_headkv_streambalance": e5_headkv_streambalance,
            "tri_swa_gate": swa_gate,
            "sigreg_and_mtp": sigreg_and_mtp, "masked_accumulation": accumulation,
            "resume_fp32": lambda: bit_exact_resume(root, joint=False, v30_dynamics=True),
            "resume_joint": lambda: bit_exact_resume(root, joint=True, v30_dynamics=True),
            "resume_consolidated": lambda: bit_exact_resume(root, joint=True, accelerated=True, v30_dynamics=True),
            "resume_v27_legacy": lambda: bit_exact_resume(root, joint=True, v30_dynamics=False),
            "corruption_and_rotation": lambda: recovery(root), "cli": lambda: cli_smoke(root),
        }
        for name, fn in cases.items():
            try:
                value = fn()
                require(not torch.cuda.is_initialized(), "Unexpected CUDA initialization")
                report["checks"][name] = dict(status="PASS", **value)
                print("PASS", name, flush=True)
            except Exception as exc:
                traceback.print_exc()
                report["checks"][name] = dict(status="FAIL", error_type=type(exc).__name__)
    report["passed"] = sum(row["status"] == "PASS" for row in report["checks"].values())
    report["total"] = len(report["checks"])
    report["status"] = "PASS" if report["passed"] == report["total"] else "FAIL"
    report["source_sha256"] = {p.name: sha256_file(p) for p in sorted(ROOT.glob("*.py"))}
    atomic_json(ROOT/"audit_510m_cpu.json", report)
    print(f'{report["status"]} {report["passed"]}/{report["total"]} CPU checks')
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

