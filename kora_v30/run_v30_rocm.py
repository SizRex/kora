"""Kora v3.0 (Wave 14) Local ROCm Pass 3 / Eager Arena Runner (103.8M / A56.6M).

Supports all Hydrogen dynamics arms (E1-E5, E_Stack), Neon architecture arms
(V1-V5, V_Stack), EV_GrandStack, and arbitrary CUSTOM:e1+v2+... combinations.

Features:
- Engines: `--engine pass3` (ROCm Pass 3 HIP fast path, zero edits to read-only
  kernel folders), `--engine eager` (CPU/GPU PyTorch reference), and `--engine pass4`
  (Pass 4 readiness/hook inspector without modifying Pass 4 sources).
- Exact 64 / 256 / 512 MiB data schedules, `--seed 4829` or `9059`, `--import-base-from`.
- Zero host synchronizations inside training steps (device-resident metrics,
  materialized only at explicit log/probe/checkpoint boundaries).
- Full Tri-SWA gating (D3 or E5 3% [128, 4096] scale-safe), natural 4-domain eval,
  live geometry probe, all 6 benchmarks (ARC/Hella/PIQA/LAMBADA/HumanEval/MBPP),
  5,000-draw paired bootstrap, erosion metric, `--save-ckpts`, and strict resume
  contract checking (mib / steps / total_steps / seed / arm / flags / engine / schedule_sha).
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
os.environ.setdefault("KORA_CACHE_ONLY", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _sub in reversed((
    "kora_v30",
    "kora_v28",
    "kora_v27",
    "kora_v27/rocm_pass3",
    "kora_v25",
    "kora_v30_local",
    "kora_v28_local",
    "kora_v27_local",
    "kora_v26_local",
    "kora_v25_dream",
    "kora_v2_local_lab",
)):
    _p = _ROOT / _sub
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import v11_core as core  # noqa: E402
import v11_data as data  # noqa: E402
import v11_eval  # noqa: E402
import v11_frontier as frontier  # noqa: E402
import v11_moe as moe_mod  # noqa: E402
import v11_optim  # noqa: E402
import v27_optim  # noqa: E402
import v28_sigreg  # noqa: E402
import v30_arms  # noqa: E402
import v30_optim  # noqa: E402

BENCHMARK_KEYS = ("arc", "hella", "piqa", "lambada", "human", "mbpp")


# ---------------------------------------------------------------------------
# Pass 4 Compatibility & Integration Hook Summary (Read-Only Analysis)
# ---------------------------------------------------------------------------

def pass4_compatibility(flags: frozenset[str]) -> dict:
    """Report exact Pass 3 & Pass 4 engine compatibility and required Pass 4 hooks."""
    p4_native = []
    p4_hooks = []

    if "v1" in flags:
        p4_native.append("V1_DeepPyramidFFN: all widths in [64, 2304], Pass4MuonPlan + dense_up_p4 natively legal")
    if "v2" in flags:
        p4_hooks.append(
            "V2_StreamMatchedSem: SemProduct (sem_product_fwd_p4/bwd_p4) untouched; hook V2 per-head RMSNorm + "
            "sharpness gate + stream-RMS write into pass4_trunk.Micro.block before Entry(change=None)"
        )
    if "v3" in flags:
        p4_hooks.append(
            "V3_DualBandEngram: tables [262144, 16] stay Sinkhorn-legal; update engram hash slot mapping "
            "(5x bi + 2x tri + 1x skip2) and hook RMS dual-band stream-RMS write in Micro.block"
        )
    if "v4" in flags:
        p4_hooks.append(
            "V4_MultiAnchorValRoute: qkv_post_p4 / PackedPost / gqa_fwd_p4 untouched; carry ephemeral v_anchors "
            "(V0, V3, V6) in Boundary and append DepthRoute anchor after trunk3.Depth.apply"
        )
    if "v5" in flags:
        p4_hooks.append(
            "V5_BilinearCopyVerify: dual_copy_fwd_p4/bwd_p4 untouched; add 6-line pointwise (phi0, phi1, psi) "
            "epilogue in pass4_ops.pointer_p4"
        )
    if "e1" in flags:
        p4_hooks.append(
            "E1_SIZ_D1: replace lse^2 with relu(lse - (ln(V)+4.5))^2 (5e-4) in copy_ce_p4 and add centered "
            "homeostatic decay (wd_c=0.006 above rms=0.095) in balance_sweep_p4 phase 5"
        )
    if "e2" in flags:
        p4_hooks.append(
            "E2_AdaSemReg: stage 16 static projections in SIGRegHook, write piecewise delay/ramp weight to "
            "scalars[SIGREG], use AdaFastSIGRegFn softplus hinge + reader_gate_ema in sem_commit_p4"
        )
    if "e3" in flags:
        p4_hooks.append(
            "E3_HeadMuon_ZClip4: (2, 32, 512) pointer.v split is already Pass4MuonPlan-native; extend ClipPlan "
            "and clip_scale_p4 from 2 to 4 spike-only buckets"
        )
    if "e4" in flags:
        p4_hooks.append(
            "E4_HashGuard: add per-65K-slice active hit mean in balance_start_p4 and SNR-gated collision decay "
            "(0.004 / 0.015) in balance_sweep_p4 phase 5"
        )
    if "e5" in flags:
        p4_hooks.append(
            "E5_HeadKV_StreamBalance: 2x(256,512) K/V + 8x(64,512) Q splits are Pass4MuonPlan-native; add "
            "adamw_p4 kind=3 mHC2 0.50 soft ceiling and 3% [128, 4096] TriSWA window"
        )

    direct_pass4_ready = len(p4_hooks) == 0
    return dict(
        flags=sorted(flags),
        pass3_ready=True,
        pass3_active_fast_paths=[
            "MoE (SquaredExperts + router + hc_combine)",
            "GQA (prepare_qkv + Attention)",
            "SemProduct (Product + Select + WeightedRead)",
            "DualCopyDoc (_Copy + dual_witness)",
            "HC + Canon (Entry + _HCExit)",
            "DepthRoute (Depth)",
            "LinearCE (copy_ce or analytic E1LinearCopyCE)",
            "NorMuon (V30MuonPlan)",
        ],
        pass4_drop_in_ready=direct_pass4_ready,
        pass4_native_features=p4_native,
        pass4_required_hooks=p4_hooks,
    )


# ---------------------------------------------------------------------------
# Strict Resume Contract & Checkpoint Persistence
# ---------------------------------------------------------------------------

def build_resume_contract(
    *,
    arm: str,
    flags: frozenset[str],
    seed: int,
    mib: int,
    steps: int,
    total_steps: int,
    schedule_sha: str,
    engine: str,
    micro_b: int,
    accum: int,
) -> dict:
    return dict(
        schema="kora_v30_resume_v1",
        arm=str(arm),
        flags=sorted(flags),
        seed=int(seed),
        mib=int(mib),
        steps=int(steps),
        total_steps=int(total_steps),
        schedule_sha=str(schedule_sha),
        engine=str(engine),
        micro_b=int(micro_b),
        accum=int(accum),
    )


def verify_resume_contract(saved: dict, expected: dict) -> None:
    mismatches = []
    for key in ("schema", "arm", "flags", "seed", "mib", "steps", "total_steps", "schedule_sha", "engine", "micro_b", "accum"):
        if saved.get(key) != expected.get(key):
            mismatches.append(f"{key}: saved={saved.get(key)!r} != expected={expected.get(key)!r}")
    if mismatches:
        raise ValueError("Resume checkpoint contract mismatch: " + "; ".join(mismatches))


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _atomic_json_write(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _clip_state_dict(runner) -> dict:
    if runner.use_e3:
        return {"kind": "zclip4", "buckets": {k: zc.state_dict() for k, zc in runner.zclip4.items()}}
    return {
        "kind": "d4",
        "route": {
            "step_count": runner.route_clip.step_count.detach().cpu().clone(),
            "mu": runner.route_clip.mu.detach().cpu().clone(),
            "m2": runner.route_clip.m2.detach().cpu().clone(),
        },
        "trunk": {
            "step_count": runner.trunk_clip.step_count.detach().cpu().clone(),
            "mu": runner.trunk_clip.mu.detach().cpu().clone(),
            "m2": runner.trunk_clip.m2.detach().cpu().clone(),
        },
    }


def _load_clip_state_dict(runner, state: dict) -> None:
    if runner.use_e3:
        if state.get("kind") != "zclip4":
            raise ValueError(f"Expected zclip4 clip state, got {state.get('kind')!r}")
        for k, zc in runner.zclip4.items():
            zc.load_state_dict(state["buckets"][k])
    else:
        if state.get("kind") != "d4":
            raise ValueError(f"Expected d4 clip state, got {state.get('kind')!r}")
        for name, obj in (("route", runner.route_clip), ("trunk", runner.trunk_clip)):
            src = state[name]
            obj.step_count.copy_(src["step_count"].to(device=obj.step_count.device, dtype=obj.step_count.dtype))
            obj.mu.copy_(src["mu"].to(device=obj.mu.device, dtype=obj.mu.dtype))
            obj.m2.copy_(src["m2"].to(device=obj.m2.device, dtype=obj.m2.dtype))


def save_training_checkpoint(
    path: Path,
    *,
    contract: dict,
    step_completed: int,
    model,
    opt,
    runner,
    swa: v30_optim.StreamingTriSWA | None,
    probe_curve: list[dict],
    sr_trace: list[dict],
) -> None:
    dev = next(model.parameters()).device
    payload = dict(
        contract=contract,
        step_completed=int(step_completed),
        model_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        opt_state=opt.state_dict(),
        clip_state=_clip_state_dict(runner),
        reader_gate_ema=(
            model.reader_gate_ema.detach().cpu().clone() if hasattr(model, "reader_gate_ema") else None
        ),
        swa_state=swa.state_dict() if swa is not None else None,
        probe_curve=probe_curve,
        sr_trace=sr_trace,
        rng_cpu=torch.get_rng_state(),
        rng_cuda=torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
    )
    _atomic_torch_save(payload, path)


def load_training_checkpoint(
    path: Path,
    *,
    expected_contract: dict,
    model,
    opt,
    runner,
    swa: v30_optim.StreamingTriSWA | None,
) -> dict:
    dev = next(model.parameters()).device
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    verify_resume_contract(ckpt["contract"], expected_contract)
    model.load_state_dict({k: v.to(device=dev) for k, v in ckpt["model_state"].items()}, strict=True)
    opt.load_state_dict(ckpt["opt_state"])
    _load_clip_state_dict(runner, ckpt["clip_state"])
    if ckpt.get("reader_gate_ema") is not None and hasattr(model, "reader_gate_ema"):
        model.reader_gate_ema.copy_(ckpt["reader_gate_ema"].to(device=dev, dtype=model.reader_gate_ema.dtype))
    if swa is not None and ckpt.get("swa_state") is not None:
        swa.load_state_dict(ckpt["swa_state"])
    torch.set_rng_state(ckpt["rng_cpu"])
    if dev.type == "cuda" and ckpt.get("rng_cuda") is not None:
        torch.cuda.set_rng_state(ckpt["rng_cuda"], dev)
    return dict(
        step_completed=int(ckpt["step_completed"]),
        probe_curve=list(ckpt.get("probe_curve", [])),
        sr_trace=list(ckpt.get("sr_trace", [])),
    )


# ---------------------------------------------------------------------------
# Eager Training Runner (Zero Host Syncs Inside step(), Works on CPU & GPU)
# ---------------------------------------------------------------------------

class V30EagerRunner:
    """Pure-PyTorch Wave 14 training step for CPU Stage-0 audit and eager GPU runs.

    Zero host synchronizations inside `step()` — returns device tensors only.
    """

    def __init__(self, model, opt, micro_b: int = 6, accum: int = 2):
        self.model = model
        self.opt = opt
        self.micro_b = int(micro_b)
        self.accum = int(accum)
        self.flags = getattr(model, "v30_flags", frozenset())
        self.v27_flags = getattr(model, "v27_flags", v30_arms.V27_BASE_FLAGS)
        self.device = model.emb.weight.device
        self.bf16 = self.device.type == "cuda"
        self.adam_peak = v11_optim.ADAM_PEAK
        self.use_e1 = "e1" in self.flags
        self.use_e2 = "e2" in self.flags
        self.use_e3 = "e3" in self.flags
        self.use_e4 = "e4" in self.flags
        self.use_e5 = "e5" in self.flags
        if self.device.type == "cpu":
            model.configure_dispatch("exact")
        else:
            model.configure_dispatch("tiled")

        if self.use_e3:
            self.buckets = v30_optim.partition_zclip4_params(model, opt)
            self.zclip4 = {
                "vocab": v30_optim.SpikeOnlyDeviceZClip(self.device, max_clip=0.85),
                "trunk_adam": v30_optim.SpikeOnlyDeviceZClip(self.device, max_clip=0.65),
                "ptr_vec": v30_optim.SpikeOnlyDeviceZClip(self.device, max_clip=0.90),
                "hc_route": v30_optim.SpikeOnlyDeviceZClip(self.device, max_clip=0.55),
            }
            self.route_params = self.trunk_params = None
            self.route_clip = self.trunk_clip = None
        else:
            self.buckets = self.zclip4 = None
            self.route_params, self.trunk_params = v30_optim.partition_d4_params_v30(model, opt)
            self.route_clip = v27_optim.DisjointDeviceZClip(self.device, max_clip=0.55)
            self.trunk_clip = v27_optim.DisjointDeviceZClip(self.device, max_clip=0.85)
        self.last_sr: dict[str, torch.Tensor] = {}

    @contextlib.contextmanager
    def execute(self):
        yield

    def restore_for_eval(self) -> None:
        pass

    def step(self, x: torch.Tensor, y: torch.Tensor, step_1based: int, total_steps: int) -> dict:
        """One complete accumulated Wave 14 update with zero host syncs."""
        model, opt = self.model, self.opt
        progress = step_1based / total_steps
        lr_factor = v30_optim.schedule_factor_v30(step_1based, total_steps, self.v27_flags)
        v30_optim.apply_v30_cooldown(model, opt, progress, lr_factor)
        toks_per_step = x.numel()
        ctrl_lr = 0.0
        for group in opt.param_groups:
            mult = v30_optim.group_mult_v30(group, step_1based, total_steps, toks_per_step, self.v27_flags)
            group["lr"] = lr_factor * self.adam_peak * mult
            if group.get("group") == "control":
                ctrl_lr = group["lr"]

        opt.zero_grad(set_to_none=True)
        valid = (y >= 0) & (y != core.BOS)
        valid_count = valid.sum()
        denom = valid_count.clamp_min(1)

        counts_by_site: dict[str, torch.Tensor] = {}
        slots: dict[str, list[torch.Tensor]] = {}
        gate_sums = (
            {k: torch.zeros((), device=self.device, dtype=torch.float32) for k in model.semantic}
            if self.use_e2
            else None
        )
        total_loss = torch.zeros((), device=self.device, dtype=torch.float64)
        total_ce = torch.zeros((), device=self.device, dtype=torch.float64)
        last_sr: dict = {}

        for a_idx in range(self.accum):
            sl = slice(a_idx * self.micro_b, (a_idx + 1) * self.micro_b)
            keep = valid[sl]
            weight = keep.sum().double() / denom
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                loss, info = model.objective(
                    x[sl],
                    y[sl],
                    step=step_1based,
                    steps=total_steps,
                    step_seed=step_1based * self.accum + a_idx,
                )
            (loss * weight.float()).backward()
            with torch.no_grad():
                total_loss.add_(loss.detach().double() * weight)
                total_ce.add_(info["ce_loss"].double() * weight)
                last_sr = info.get("sr_stats", {})
                for key, rec in info["moe"].items():
                    row = moe_mod.histogram(rec["ids"], 12, keep)
                    counts_by_site[key] = row if key not in counts_by_site else counts_by_site[key] + row
                for key, rec in info["semantic"].items():
                    slots.setdefault(key, []).append(rec["slots"].detach())
                    if gate_sums is not None:
                        gate_sums[key].add_((rec["gate"].float() * keep).sum())
            del info, loss

        if self.use_e3:
            gn_vocab = self.zclip4["vocab"].step_clip_(self.buckets["vocab"])
            gn_trunk_adam = self.zclip4["trunk_adam"].step_clip_(self.buckets["trunk_adam"])
            gn_ptr_vec = self.zclip4["ptr_vec"].step_clip_(self.buckets["ptr_vec"])
            gn_hc_route = self.zclip4["hc_route"].step_clip_(self.buckets["hc_route"])
            route_norm = torch.hypot(gn_ptr_vec, gn_hc_route)
            trunk_norm = torch.hypot(gn_vocab, gn_trunk_adam)
        else:
            route_norm = self.route_clip.step_clip_(self.route_params)
            trunk_norm = self.trunk_clip.step_clip_(self.trunk_params)
        gnorm_t = torch.hypot(route_norm, trunk_norm)

        opt.muon.step()
        if opt.sinkhorn is not None:
            v30_optim.sinkhorn_step_v30(opt.sinkhorn, None, use_d1=True, use_e1=self.use_e1, use_e4=self.use_e4)
        opt.adamw.step()
        if ctrl_lr > 0.0:
            v30_optim.d2_anchor_control_logits_(opt, ctrl_lr)
            if self.use_e5:
                v30_optim.e5_anchor_hc_projs_(model, ctrl_lr)

        with torch.no_grad():
            for key, count in counts_by_site.items():
                model.layers[int(key)].experts.commit(count)
            if len(model.semantic) > 0:
                merged = {k: (v[0] if len(v) == 1 else torch.cat(v, dim=0)) for k, v in slots.items()}
                if self.use_e2:
                    v30_arms.commit_e2_readers(model.semantic, merged, valid)
                    denom_f = denom.float()
                    for idx, key in enumerate(model.semantic):
                        model.reader_gate_ema[idx].lerp_(gate_sums[key] / denom_f, 0.05)
                else:
                    core.commit_readers(model.semantic, merged, valid, True)
            counts_stack = torch.stack([counts_by_site[str(i)] for i in model.sites])

        self.last_sr = last_sr
        return dict(
            ce=total_ce,
            loss=total_loss,
            gnorm=gnorm_t,
            route_norm=route_norm,
            trunk_norm=trunk_norm,
            counts=counts_stack,
            valid=valid_count,
            sr_stats=last_sr,
        )


# ---------------------------------------------------------------------------
# ROCm Pass 3 Fast-Path Adapters (Lazy Imported Only on GPU Pass 3)
# ---------------------------------------------------------------------------

def _load_pass3_modules():
    import attention_pass3 as p3_attn
    import rocm_copy_pass3 as p3_copy
    import rocm_fast as p2
    import rocm_fast_pass3 as p3
    import rocm_kernels_pass3 as p3_hip
    import rocm_optim_pass3 as p3_optim
    import rocm_trunk_pass3 as p3_trunk
    import semantic_pass3 as p3_sem

    return types.SimpleNamespace(
        p2=p2,
        p3=p3,
        p3_copy=p3_copy,
        p3_optim=p3_optim,
        p3_trunk=p3_trunk,
        p3_hip=p3_hip,
        p3_attn=p3_attn,
        p3_sem=p3_sem,
    )


def build_v30_muon_plan(opt_muon, p):
    """Generalized Pass 3 HIP NorMuon plan supporting V1..V5 widths & E3/E5 splits."""

    class V30MuonPlan(p.p3_optim.MuonPlan):
        def __init__(self, opt, *, symmetric=True, fused=True):
            p.p2._MuonPlan.__init__(self, opt, symmetric)
            self.fused = fused
            self.group_ids = tuple(id(g) for g in opt.param_groups)
            merged = {}
            for (r, ld, norm, cwd), rows in self.batches.items():
                short = {32: 64, 128: 256}.get(r, r)
                if short not in (64, 256, 512) or ld % 32 != 0 or not (norm and cwd):
                    raise ValueError(f"Unsupported V30 Muon shape: short={short}, ld={ld}")
                for param, _g, pos, row, m, n in rows:
                    if not (
                        min(m, n) <= short
                        and max(m, n) <= ld
                        and pos + m * n <= param.numel()
                        and row + m <= param.numel() // n
                        and (m * n) % 4 == 0
                        and pos % 4 == 0
                    ):
                        raise ValueError(f"Invalid V30 Muon slice: shape={param.shape} m={m} n={n}")
                merged.setdefault((short, ld, norm, cwd), []).extend(rows)
            self.batches = merged

    return V30MuonPlan(opt_muon)


def _v2_sem_read_pass3(reader, h, info, bank, p):
    """Pass 3 HIP SemProduct (Product + Select + WeightedRead) with V2 stream-matched epilogue."""
    with torch.autocast(h.device.type, enabled=False):
        z = reader.pre(h.float())
        q = reader.query(z).reshape(-1, 4, 2, 32).transpose(0, 1)
        a, b = F.normalize(q, dim=-1, eps=1.0e-8).unbind(2)
        tau = reader.log_tau.clamp(math.log(2.0), math.log(32.0)).exp()[:, None, None]
        left = p.p3_sem.Product.apply(a, F.normalize(bank.k1, dim=-1)) * tau
        right = p.p3_sem.Product.apply(b, F.normalize(bank.k2, dim=-1)) * tau
        pair = F.normalize(torch.cat((a[..., :8], b[..., :8]), -1), dim=-1)
        d = p.p3_sem.Product.apply(pair, F.normalize(bank.u, dim=-1))
        term = d - d.mean(-1, keepdim=True)
        ids_s, raw_s = p.p3_sem.Select.apply(
            left.contiguous(), right.contiguous(), term.contiguous(), reader.b1, reader.b2
        )
        prob_s = raw_s.softmax(-1)
        bs, t = h.shape[:2]
        shape = (bs, t, 4, 4)
        idx = ids_s.transpose(0, 1).reshape(shape)
        prob = prob_s.transpose(0, 1).reshape(shape)
        r_raw = p.p3_sem.WeightedRead.apply(bank.values.weight, idx, prob, reader.offset).unflatten(-1, (4, 64))
    return reader._epilogue_scaled(h, z, r_raw, prob, idx, info)


def _pointer_pass3_v30(module, h, x, a, prev, rel, y, draw, p):
    """Pass 3 HIP FlashDualCopyDoc (_Copy) with optional V5 zero-FLOP bilinear verification."""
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
    ctx_h, peak, sharp, lift, mass = p.p3_copy._Copy.apply(*operands, meta, par, ctrl, p.p3_copy.COPY_TILE)
    ctx = ctx_h.transpose(1, 2).reshape(batch, t, 64).to(h.dtype)

    present = (rel > 0) & (x != core.BOS)
    use_v5 = getattr(module, "use_v5", False)
    if use_v5:
        present_f = present.float()
        c0_hat = F.rms_norm(ctx_h[:, 0].float(), (32,), eps=1e-5)
        c1_hat = F.rms_norm(ctx_h[:, 1].float(), (32,), eps=1e-5)
        inv_sqrt_d = 1.0 / math.sqrt(32.0)
        phi0 = present_f * inv_sqrt_d * (module.w_ver[0].float() * q[:, :, 0].float() * c0_hat).sum(-1)
        phi1 = present_f * inv_sqrt_d * (module.w_ver[1].float() * q[:, :, 1].float() * c1_hat).sum(-1)
        psi = present_f * inv_sqrt_d * (module.w_agr.float() * c0_hat * c1_hat).sum(-1)
    else:
        phi0 = phi1 = psi = None

    u = module.u_cmp
    mix = (
        base
        + u[0] * (peak[:, 0] - peak[:, 1])
        + u[1] * (sharp[:, 0] - sharp[:, 1])
        + u[2] * (lift[:, 0] - lift[:, 1])
    )
    if use_v5:
        mix = mix + module.v_mix[0].float() * phi0 - module.v_mix[1].float() * phi1
    pi0 = mix.sigmoid()
    pi1 = 1.0 - pi0
    high = pi0 * peak[:, 0] + pi1 * peak[:, 1]
    mass_mix = pi0 * mass[:, 0] + pi1 * mass[:, 1]
    gate = module.gate(torch.cat((h, ctx, high.unsqueeze(-1)), -1)).float().squeeze(-1)
    gate = (
        gate
        + pi0 * (module.witness[0].trust * lift[:, 0])
        + pi1 * (module.witness[1].trust * lift[:, 1])
        + module.w_sharp[0] * sharp[:, 0]
        + module.w_sharp[1] * sharp[:, 1]
    )
    if use_v5:
        gate = (
            gate
            + pi0 * (module.v_gate[0].float() * phi0)
            + pi1 * (module.v_gate[1].float() * phi1)
            + module.v_agr_gate.float() * psi
        )

    if module.training and module.dropout:
        draw = torch.rand(gate.shape, device=x.device) if draw is None else draw
        present = present & (draw >= getattr(module, "drop_buf", module.dropout))

    return dict(
        target_mass_tensor=mass_mix,
        target_mass=mass_mix.detach(),
        src=x,
        gate_logit=gate,
        pre_gate=gate,
        enabled=present,
        guard_weight=module.confidence,
        lam=torch.where(present, gate.sigmoid(), 0.0),
        lift=(pi0 * lift[:, 0] + pi1 * lift[:, 1]).detach(),
        pi0=pi0.detach(),
    )


def _bridge_body_v30(layer, x, rope, allowed, i, value0, route, rel, change, before, use_v4: bool, p):
    b, t = rel.shape
    z, c1, carry = p.p3_trunk.entry(layer, 0, x, rel, change=change, before=before)
    if use_v4:
        v_ref = None if i == 0 else route.blend_anchors(value0, dtype=value0[0].dtype, stable=False).to(value0[0].dtype)
        q, k, v, gate = p.p3_trunk.prepare_qkv(layer, z, rope, v_ref, route)
        v_bt = v.view(b, t, layer.c.kv, layer.c.head).transpose(1, 2)
        if i == 0:
            value0 = (v_bt,)
        elif i in v30_arms.V4_ANCHOR_LAYERS:
            value0 = (*value0, v_bt)
    else:
        q, k, v, gate = p.p3_trunk.prepare_qkv(layer, z, rope, value0, route)
        if i == 0:
            value0 = v.view(b, t, layer.c.kv, layer.c.head).transpose(1, 2)
    a = p.p3_attn.Attention.apply(q, k, v, allowed.bounds, gate).view(b, t, layer.c.heads, layer.c.head)
    d = layer.out(a.flatten(2)).contiguous()
    z, c2, mid = p.p3_trunk.entry(layer, 1, carry, rel, c1, d)
    pre = layer.up(z)
    y = p.p3_trunk.Square.apply(pre) if (pre.numel() % 8 == 0 and pre.data_ptr() % 16 == 0) else F.relu(pre).square()
    out, read, info = p.p2._exit_stage(layer, z, layer.down(y), mid, c2, boundary=True)
    return out, value0, info, read


def _bridge_v30(model, ids, rel, allowed, draws, labels, *, collect_sem: bool, p):
    flags = model.v30_flags
    use_v2 = "v2" in flags
    use_v3 = "v3" in flags
    use_v4 = "v4" in flags

    a, b = core.history_ids(ids, None)
    if use_v3:
        mem = model.memory(a, b, ids, None if draws is None else draws[0])
    else:
        mem = p.p3_copy.static_memory(model.memory, a, b, ids, None if draws is None else draws[0])

    rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
    x = frontier.seed_streams(model.emb(ids), model.streams).contiguous()
    before = frontier.read_streams(x)
    info = dict(semantic={}, depth={}, moe={}, address_replays=0)
    value0 = bank = None
    spheres = [] if collect_sem else None

    for i, block in enumerate(model.layers):
        h = before
        new_anchor = None
        if i % model.c.depth_stride == 0:
            new_anchor = F.rms_norm(h.float(), (model.c.d,), eps=1e-5).unsqueeze(-2)
            if not use_v4:
                bank = new_anchor if bank is None else torch.cat((bank, new_anchor), -2)
        route = None
        if i:
            route = model.depth[str(i)]
            h, info["depth"][str(i)], bank = p.p3_trunk.Depth.apply(
                h, bank, route.query, route.identity_logit, False
            )
        if use_v4 and new_anchor is not None:
            bank = new_anchor if bank is None else torch.cat((bank, new_anchor), -2)

        key = str(i)
        if use_v2 or use_v3:
            # Update streams explicitly for independent stream-RMS writes, then feed
            # zero-diff (h_zero, h_zero) into Pass 3 fused hc_canon (exact forward & backward!).
            x = x + (h - before).unsqueeze(-2)
            if i in model.c.static_layers:
                h_in = frontier.read_streams(x)
                idx_s = model.c.static_layers.index(i)
                if use_v3:
                    x = model.memory.inject_streams(x, h_in, mem, idx_s)
                else:
                    h_out = model.memory.inject(h_in, mem, idx_s)
                    x = x + (h_out - h_in).unsqueeze(-2)
            if key in model.semantic:
                reader = model.semantic[key]
                h_in = frontier.read_streams(x)
                if spheres is not None:
                    spheres.extend(v28_sigreg.collect_sem_query_spheres(reader, h_in))
                detail = {}
                if use_v2:
                    scaled_y = _v2_sem_read_pass3(reader, h_in, detail, model.bank, p)
                    sigma = x.detach().float().pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
                    alpha = (0.35 * torch.sigmoid(reader.stream_scale.float())).view(1, 1, 2, 1)
                    x = x + (alpha * sigma * scaled_y.unsqueeze(-2)).to(x.dtype)
                else:
                    h_out = reader(h_in, detail, model.bank, None, key, None, ids, None)
                    x = x + (h_out - h_in).unsqueeze(-2)
                info["semantic"][key] = detail
            x = x.contiguous()
            h_zero = frontier.read_streams(x).detach().contiguous()
            x, value0, details, before = _bridge_body_v30(
                block, x, rope, allowed, i, value0, route, rel, h_zero, h_zero, use_v4, p
            )
        else:
            if i in model.c.static_layers:
                h = model.memory.inject(h, mem, model.c.static_layers.index(i))
            if key in model.semantic:
                reader = model.semantic[key]
                if spheres is not None:
                    spheres.extend(v28_sigreg.collect_sem_query_spheres(reader, h))
                detail = {}
                h = reader(h, detail, model.bank, None, key, None, ids, None)
                info["semantic"][key] = detail
            x, value0, details, before = _bridge_body_v30(
                block, x, rope, allowed, i, value0, route, rel, h.contiguous(), before, use_v4, p
            )

        if details is not None:
            info["moe"][key] = details

    h_lm = model.final(p.p3.backout(model, x, bank))
    draw = None if draws is None else draws[1]
    info["pointer"] = _pointer_pass3_v30(model.pointer, h_lm, ids, a, b, rel, labels, draw, p)
    if spheres is not None:
        info["spheres"] = torch.cat(spheres, dim=0)
    return h_lm, info


class V30Pass3Runner:
    """ROCm Pass 3 HIP training runner for all Kora v3.0 Wave 14 arms.

    Keeps Pass 3's core MoE, GQA, SemProduct, DualCopyDoc, HC, Canon, LinearCE,
    and NorMuon fast paths active with zero host syncs inside `step()`.
    """

    def __init__(self, model, opt, micro_b: int = 6, accum: int = 2):
        self.p = _load_pass3_modules()
        self.model = model
        self.opt = opt
        self.micro_b = int(micro_b)
        self.accum = int(accum)
        self.flags = getattr(model, "v30_flags", frozenset())
        self.v27_flags = getattr(model, "v27_flags", v30_arms.V27_BASE_FLAGS)
        self.device = model.emb.weight.device
        self.options = self.p.p2.fast_options(micro_b)
        self.adam_peak = v11_optim.ADAM_PEAK
        self.use_e1 = "e1" in self.flags
        self.use_e2 = "e2" in self.flags
        self.use_e3 = "e3" in self.flags
        self.use_e4 = "e4" in self.flags
        self.use_e5 = "e5" in self.flags
        self.use_v2 = "v2" in self.flags
        self._saved_methods: dict = {}

        self.p.p3_hip.module()
        saved_sem = None
        if self.use_v2:
            saved_sem = model.semantic
            model.semantic = torch.nn.ModuleDict()
        p2_opts = dataclasses.replace(
            self.options,
            witness=False,
            bag=(not self.use_v2),
            depth=True,
            interlayer=False,
        )
        try:
            self.p.p2.configure(model, p2_opts)
        finally:
            if saved_sem is not None:
                model.semantic = saved_sem

        for layer in model.layers:
            if hasattr(layer, "_plain_forward"):
                layer.forward = layer._plain_forward
            if hasattr(layer, "_plain_attention"):
                layer.attention = layer._plain_attention
            layer._gated_qkv = True

        for w in model.pointer.witness:
            self._saved_methods[("w", id(w))] = (w, "forward", w.forward)
            w.forward = types.MethodType(self.p.p3.dual_witness, w)

        if not self.use_v2:
            for r in model.semantic.values():
                self._saved_methods[("sem_s", id(r))] = (r, "scores", r.scores)
                self._saved_methods[("sem_f", id(r))] = (r, "forward", r.forward)
                r.scores = types.MethodType(self.p.p3_sem.scores, r)
                r.forward = types.MethodType(self.p.p3_sem.forward, r)

        self.muon = build_v30_muon_plan(opt.muon, self.p)

        if self.use_e3:
            self.buckets = v30_optim.partition_zclip4_params(model, opt)
            self.zclip4 = {
                "vocab": v30_optim.SpikeOnlyDeviceZClip(self.device, max_clip=0.85),
                "trunk_adam": v30_optim.SpikeOnlyDeviceZClip(self.device, max_clip=0.65),
                "ptr_vec": v30_optim.SpikeOnlyDeviceZClip(self.device, max_clip=0.90),
                "hc_route": v30_optim.SpikeOnlyDeviceZClip(self.device, max_clip=0.55),
            }
            self.route_params = self.trunk_params = None
            self.route_clip = self.trunk_clip = None
        else:
            self.buckets = self.zclip4 = None
            self.route_params, self.trunk_params = v30_optim.partition_d4_params_v30(model, opt)
            self.route_clip = v27_optim.DisjointDeviceZClip(self.device, max_clip=0.55)
            self.trunk_clip = v27_optim.DisjointDeviceZClip(self.device, max_clip=0.85)
        self.last_sr: dict[str, torch.Tensor] = {}

    def restore_for_eval(self) -> None:
        for obj, attr, orig in self._saved_methods.values():
            setattr(obj, attr, orig)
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
            stack.enter_context(self.p.p2.execution(self.model, self.options))
            if not self.use_v2:
                stack.enter_context(patch.object(Semantic, "select", self.p.p3_sem.selector(Semantic.select)))
            stack.enter_context(
                patch.object(moe_mod, "dispatch", self.p.p3.eval_dispatch(moe_mod.dispatch, self.model))
            )
            stack.enter_context(
                patch.object(moe_mod, "selection", self.p.p3_trunk.router(moe_mod.selection, self.model))
            )
            stack.enter_context(patch.object(self.p.p2, "_Grouped", self.p.p3_trunk.SquaredExperts))
            stack.enter_context(patch.object(self.p.p2, "packed_attention", self.p.p3.packed_attention))
            yield

    def _objective_pass3(self, x, y, *, step_seed: int, lam_sem: float):
        model = self.model
        p = self.p
        bounds = p.p3_attn.spans(x)
        rel = (torch.arange(x.numel(), device=x.device) - bounds[:, 0]).view_as(x)
        allowed = p.p3.Packed(None, bounds)
        labels = y.masked_fill(y == core.BOS, -100)

        h, info = _bridge_v30(model, x, rel, allowed, None, labels, collect_sem=(lam_sem > 0.0), p=p)
        if self.use_e1:
            ce_loss, parts = v30_arms.e1_linear_ce_fast(
                h,
                model.emb.weight[: core.V],
                labels,
                info["pointer"],
                model.anchor_buf,
                z_floor=v30_arms.E1_Z_FLOOR,
                z_coef=v30_arms.E1_Z_COEF,
                chunk=2048,
            )
        else:
            ce_loss, parts = p.p3_copy.linear_ce(
                h,
                model.emb.weight[: core.V],
                labels,
                info["pointer"],
                model.anchor_buf,
                model.c.z_loss,
                p.p3_copy.CE_TILE,
            )

        total_loss = ce_loss
        sr_stats = {}
        if lam_sem > 0.0:
            spheres = info.pop("spheres")
            valid_mask = (x != core.BOS).reshape(-1).float()
            group_weights = v30_arms.compute_e2_group_weights(model)
            l_sem, pg_sem = v30_arms.ada_sigreg(
                model.sigreg,
                spheres,
                valid_mask,
                group_weights,
                num_slices=v30_arms.E2_SLICES,
                floor=v30_arms.E2_FLOOR,
                beta_h=v30_arms.E2_BETA_HINGE,
                step_seed=step_seed,
                salt=1,
                chunk=v30_arms.E2_CHUNK,
                stride=v30_arms.E2_STRIDE,
            )
            total_loss = ce_loss + lam_sem * l_sem
            sr_stats["pg_sem"] = pg_sem
            sr_stats["l_sem"] = l_sem.detach()
            sr_stats["lam_sem"] = lam_sem

        info.update(ce_loss=ce_loss.detach(), loss_parts=parts, draft_losses=ce_loss.new_empty(0), sr_stats=sr_stats)
        return total_loss, info

    def step(self, x: torch.Tensor, y: torch.Tensor, step_1based: int, total_steps: int) -> dict:
        """One complete accumulated Pass-3 update with zero host syncs."""
        model, opt = self.model, self.opt
        progress = step_1based / total_steps
        lr_factor = v30_optim.schedule_factor_v30(step_1based, total_steps, self.v27_flags)
        v30_optim.apply_v30_cooldown(model, opt, progress, lr_factor)
        lam_sem = v30_arms.e2_sem_lambda(step_1based, total_steps) if self.use_e2 else 0.0
        toks_per_step = x.numel()
        ctrl_lr = 0.0
        for group in opt.param_groups:
            mult = v30_optim.group_mult_v30(group, step_1based, total_steps, toks_per_step, self.v27_flags)
            group["lr"] = lr_factor * self.adam_peak * mult
            if group.get("group") == "control":
                ctrl_lr = group["lr"]

        opt.zero_grad(set_to_none=True)
        valid = (y >= 0) & (y != core.BOS)
        valid_count = valid.sum()
        denom = valid_count.clamp_min(1)

        token = self.p.p2._update_casts.set({} if self.accum > 1 else None)
        counts_by_site: dict[str, torch.Tensor] = {}
        slots: dict[str, list[torch.Tensor]] = {}
        gate_sums = (
            {k: torch.zeros((), device=self.device, dtype=torch.float32) for k in model.semantic}
            if self.use_e2
            else None
        )
        total_loss = torch.zeros((), device=self.device, dtype=torch.float64)
        total_ce = torch.zeros((), device=self.device, dtype=torch.float64)
        last_sr: dict = {}
        try:
            for a_idx in range(self.accum):
                sl = slice(a_idx * self.micro_b, (a_idx + 1) * self.micro_b)
                keep = valid[sl]
                weight = keep.sum().double() / denom
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, info = self._objective_pass3(
                        x[sl], y[sl], step_seed=step_1based * self.accum + a_idx, lam_sem=lam_sem
                    )
                (loss * weight.float()).backward()
                with torch.no_grad():
                    total_loss.add_(loss.detach().double() * weight)
                    total_ce.add_(info["ce_loss"].double() * weight)
                    last_sr = info.get("sr_stats", {})
                    for key, rec in info["moe"].items():
                        row = moe_mod.histogram(rec["ids"], 12, keep)
                        counts_by_site[key] = row if key not in counts_by_site else counts_by_site[key] + row
                    for key, rec in info["semantic"].items():
                        slots.setdefault(key, []).append(rec["slots"].detach())
                        if gate_sums is not None:
                            gate_sums[key].add_((rec["gate"].float() * keep).sum())
                del info, loss
        finally:
            casts = self.p.p2._update_casts.get()
            if casts is not None:
                casts.clear()
            self.p.p2._update_casts.reset(token)

        if self.use_e3:
            gn_vocab = self.zclip4["vocab"].step_clip_(self.buckets["vocab"])
            gn_trunk_adam = self.zclip4["trunk_adam"].step_clip_(self.buckets["trunk_adam"])
            gn_ptr_vec = self.zclip4["ptr_vec"].step_clip_(self.buckets["ptr_vec"])
            gn_hc_route = self.zclip4["hc_route"].step_clip_(self.buckets["hc_route"])
            route_norm = torch.hypot(gn_ptr_vec, gn_hc_route)
            trunk_norm = torch.hypot(gn_vocab, gn_trunk_adam)
        else:
            route_norm = self.route_clip.step_clip_(self.route_params)
            trunk_norm = self.trunk_clip.step_clip_(self.trunk_params)
        gnorm_t = torch.hypot(route_norm, trunk_norm)

        self.muon.step()
        if opt.sinkhorn is not None:
            v30_optim.sinkhorn_step_v30(
                opt.sinkhorn, self.p.p3_optim, use_d1=True, use_e1=self.use_e1, use_e4=self.use_e4
            )
        opt.adamw.step()
        if ctrl_lr > 0.0:
            v30_optim.d2_anchor_control_logits_(opt, ctrl_lr)
            if self.use_e5:
                v30_optim.e5_anchor_hc_projs_(model, ctrl_lr)

        with torch.no_grad():
            for key, count in counts_by_site.items():
                model.layers[int(key)].experts.commit(count)
            if len(model.semantic) > 0:
                merged = {k: (v[0] if len(v) == 1 else torch.cat(v, dim=0)) for k, v in slots.items()}
                if self.use_e2:
                    v30_arms.commit_e2_readers(model.semantic, merged, valid)
                    denom_f = denom.float()
                    for idx, key in enumerate(model.semantic):
                        model.reader_gate_ema[idx].lerp_(gate_sums[key] / denom_f, 0.05)
                else:
                    core.commit_readers(model.semantic, merged, valid, True)
            counts_stack = torch.stack([counts_by_site[str(i)] for i in model.sites])

        self.last_sr = last_sr
        return dict(
            ce=total_ce,
            loss=total_loss,
            gnorm=gnorm_t,
            route_norm=route_norm,
            trunk_norm=trunk_norm,
            counts=counts_stack,
            valid=valid_count,
            sr_stats=last_sr,
        )


# ---------------------------------------------------------------------------
# Data Loading (64 / 256 / 512 MiB), Geometry Batch, Metrics & Arm Runner
# ---------------------------------------------------------------------------

def load_v30_arena_data(mib: int, seed: int) -> dict:
    if mib == 512:
        gen = data.generation_paths(_ROOT / "kora_pass4_rocm" / "cache_512", 512) or data.generation_paths(
            _ROOT / "local_cache_v7", 512
        )
        if gen is None:
            raise FileNotFoundError("Missing verified 512 MiB arena cache (cache_512 or local_cache_v7)")
        directory, digest = gen
        tok, streams, val, bench, _meta = data.read_generation(directory, digest, 512)
        lengths = np.array(list(map(len, data.byte_table(tok))), dtype=np.int64)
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


def build_val_geom_batch(bundle: dict, ctx: int = 512) -> torch.Tensor:
    rows = []
    for dom in ("en", "cosmo", "code", "wiki"):
        buf = []
        for doc in bundle["val"][dom][:12]:
            arr = doc.tolist() if hasattr(doc, "tolist") else list(doc)
            if not arr or arr[0] != core.BOS:
                buf.append(core.BOS)
            buf.extend(arr)
            if len(buf) >= ctx:
                break
        rows.append(buf[:ctx])
    return torch.tensor(rows, dtype=torch.long)


def materialize_sr_stats(sr: dict) -> dict[str, float]:
    out = {}
    if "pg_sem" in sr:
        pg = sr["pg_sem"]
        out["sr_sem_mean"] = float(pg.mean().item())
        out["sr_sem_max"] = float(pg.max().item())
        out["sr_sem_act"] = float((pg > v30_arms.E2_FLOOR).float().mean().item())
        out["l_sem"] = float(sr["l_sem"].item())
        out["lam_sem"] = float(sr["lam_sem"])
    return out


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
    geom_x: torch.Tensor,
    *,
    engine: str,
    device: torch.device,
    mib: int,
    seed: int,
    micro_b: int,
    max_steps: int | None,
    do_benchmarks: bool,
    save_ckpt: Path | None,
    resume_dir: Path | None,
    checkpoint_every: int,
    log_every: int = 200,
) -> dict:
    import run_v26_rocm

    canon, flags = v30_arms.resolve_v30_arm(arm_token)
    tok_path = bundle["cache_dir"] / "tokenizer.json"
    model = v30_arms.build_v30_model(arm_token, seed=seed, tokenizer_path=tok_path).train().to(device)
    opt = v30_optim.build_v30_optimizer(model, device)
    accum = 12 // micro_b
    if micro_b * accum != 12:
        raise ValueError(f"micro_b={micro_b} must divide batch=12")

    if engine == "pass3":
        runner = V30Pass3Runner(model, opt, micro_b=micro_b, accum=accum)
    elif engine == "eager":
        runner = V30EagerRunner(model, opt, micro_b=micro_b, accum=accum)
    else:
        raise RuntimeError(
            f"Pass 4 execution for {canon} is not yet compiled into kora_pass4_rocm. "
            f"Use --engine pass3 or inspect hooks via --plan-only:\n{json.dumps(pass4_compatibility(flags), indent=2)}"
        )

    sched = bundle["sched"]
    total_steps = sched.steps
    limit = total_steps if max_steps is None else min(total_steps, max_steps)
    swa = v30_optim.StreamingTriSWA(total_steps, scale_safe=("e5" in flags))
    probe_obj = v11_eval.ValidationProbe(bundle["val"], bundle["lengths"], device)
    eval_at = {round(i * limit / 10) for i in range(11)} if limit >= 100 else {0, limit}
    probe_curve: list[dict] = []
    sr_trace: list[dict] = []

    contract = build_resume_contract(
        arm=canon,
        flags=flags,
        seed=seed,
        mib=mib,
        steps=limit,
        total_steps=total_steps,
        schedule_sha=sched.sha256,
        engine=engine,
        micro_b=micro_b,
        accum=accum,
    )

    start_step = 0
    resume_path = (resume_dir / f"{canon}_s{seed}_resume.pt") if resume_dir is not None else None
    if resume_path is not None and resume_path.exists():
        restored = load_training_checkpoint(
            resume_path, expected_contract=contract, model=model, opt=opt, runner=runner, swa=swa
        )
        start_step = restored["step_completed"]
        probe_curve = restored["probe_curve"]
        sr_trace = restored["sr_trace"]
        print(f"  [RESUME {canon}] Restored step {start_step}/{limit} from {resume_path.name}", flush=True)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    print(
        f"\n=== [{canon}] engine={engine} mib={mib} flags={sorted(flags)} seed={seed} "
        f"steps={start_step}->{limit}/{total_steps} micro_b={micro_b}x{accum} ===",
        flush=True,
    )

    def run_probe_clean(step_i: int, tag: str = "") -> dict:
        from v11_semantic import Semantic

        was_sem = {}
        was_w = {}
        if engine == "pass3":
            if "v2" not in flags:
                for k, r in model.semantic.items():
                    was_sem[k] = (r.scores, r.forward)
                    r.scores = types.MethodType(Semantic.scores, r)
                    r.forward = types.MethodType(Semantic.forward, r)
            for idx_w, w in enumerate(model.pointer.witness):
                was_w[idx_w] = w.forward
                w.forward = types.MethodType(core.Witness.forward, w)
        try:
            res = probe_obj(model)
        finally:
            for k, (sc_fn, fw_fn) in was_sem.items():
                model.semantic[k].scores = sc_fn
                model.semantic[k].forward = fw_fn
            for idx_w, wf in was_w.items():
                model.pointer.witness[idx_w].forward = wf
            model.train()
        return dict(step=step_i, tag=tag, **res)

    if start_step == 0 and 0 in eval_at and limit >= 100:
        probe_curve.append(run_probe_clean(0, "init"))

    t_train_start = time.perf_counter()
    warm_steps = min(20, max(2, limit // 5))
    steady_s = 0.0
    steady_toks = 0
    total_toks = 0
    min_exp_count = 10**9
    max_step_ms = 0.0
    last_ce = last_loss = last_gnorm = 0.0
    step_ms_list: list[float] = []

    with runner.execute():
        for j in range(start_step, limit):
            step_1 = j + 1
            st = time.perf_counter()
            x, y = sched.get(j, device)
            step_out = runner.step(x, y, step_1, total_steps)
            exp_valid = int(sched.valid[j])
            total_toks += exp_valid

            need_sync = (
                step_1 == 1
                or step_1 == limit
                or step_1 % log_every == 0
                or (limit >= 100 and step_1 in eval_at)
                or (checkpoint_every > 0 and resume_path is not None and step_1 % checkpoint_every == 0)
            )
            if swa.maybe_record(model, step_1):
                pass

            if need_sync:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.perf_counter() - st
                dt_ms = dt * 1000.0
                ce_v = float(step_out["ce"].item())
                loss_v = float(step_out["loss"].item())
                gnorm_v = float(step_out["gnorm"].item())
                if not (math.isfinite(ce_v) and math.isfinite(loss_v) and math.isfinite(gnorm_v) and gnorm_v > 0.0):
                    raise FloatingPointError(f"{canon} step {step_1}: nonfinite ce={ce_v} loss={loss_v} gnorm={gnorm_v}")
                counts = step_out["counts"].cpu()
                if counts.shape != (len(model.sites), 12) or not bool((counts.sum(-1) == 2 * exp_valid).all()):
                    raise RuntimeError(f"{canon} step {step_1}: lost expert assignment!")
                min_exp_count = min(min_exp_count, int(counts.min().item()))
                last_ce, last_loss, last_gnorm = ce_v, loss_v, gnorm_v
                if j >= warm_steps:
                    steady_s += dt
                    steady_toks += exp_valid
                    max_step_ms = max(max_step_ms, dt_ms)
                    step_ms_list.append(dt_ms)

                if step_1 in eval_at and limit >= 100:
                    pr = run_probe_clean(step_1, "mid" if step_1 < limit else "final_raw")
                    probe_curve.append(pr)
                    sr_s = materialize_sr_stats(step_out["sr_stats"])
                    if sr_s:
                        sr_trace.append(dict(step=step_1, **{k: round(v, 5) for k, v in sr_s.items()}))
                    doms = pr["domains"]
                    sr_txt = (
                        f" SR_sem={sr_s['sr_sem_mean']:.4f}(lam={sr_s['lam_sem']:.4f})"
                        if "sr_sem_mean" in sr_s
                        else ""
                    )
                    print(
                        f"  [probe {step_1}/{limit}] mix={pr['mix_bpb']:.5f} en={doms['en']:.5f} "
                        f"cosmo={doms['cosmo']:.5f} code={doms['code']:.5f} wiki={doms['wiki']:.5f}{sr_txt}",
                        flush=True,
                    )
                else:
                    cur_tps = (steady_toks / steady_s) if steady_s > 0 else (exp_valid / max(dt, 1e-6))
                    print(
                        f"  step {step_1}/{limit} ce={ce_v:.5f} loss={loss_v:.5f} gnorm={gnorm_v:.4f} "
                        f"ms={dt_ms:.1f} steady_tps={cur_tps:,.0f}",
                        flush=True,
                    )

                if checkpoint_every > 0 and resume_path is not None and (step_1 % checkpoint_every == 0 or step_1 == limit):
                    save_training_checkpoint(
                        resume_path,
                        contract=contract,
                        step_completed=step_1,
                        model=model,
                        opt=opt,
                        runner=runner,
                        swa=swa,
                        probe_curve=probe_curve,
                        sr_trace=sr_trace,
                    )
            else:
                dt = time.perf_counter() - st
                dt_ms = dt * 1000.0
                if j >= warm_steps:
                    steady_s += dt
                    steady_toks += exp_valid
                    max_step_ms = max(max_step_ms, dt_ms)
                    step_ms_list.append(dt_ms)

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t_train_start
    gib = float(1 << 30)
    peak_alloc = (torch.cuda.max_memory_allocated() / gib) if device.type == "cuda" else 0.0
    peak_res = (torch.cuda.max_memory_reserved() / gib) if device.type == "cuda" else 0.0
    steady_tps = steady_toks / max(steady_s, 1e-9) if steady_toks > 0 else total_toks / max(train_s, 1e-9)
    med_ms = float(np.median(step_ms_list)) if step_ms_list else 0.0

    runner.restore_for_eval()
    model.eval()

    swa_report = None
    if limit == total_steps:
        raw_p = probe_curve[-1]["mix_bpb"] if probe_curve else probe_obj(model)["mix_bpb"]
        swa_report = swa.evaluate_and_gate(model, raw_p, lambda: probe_obj(model)["mix_bpb"])
        print(
            f"  [Tri-SWA gate] accepted={swa_report['accepted']} cand={swa_report['candidate']} "
            f"scale_safe={swa_report['scale_safe']} raw={swa_report['raw_bpb']:.5f} swa={swa_report['swa_bpb']:.5f} "
            f"snaps={swa_report['snapshots']}",
            flush=True,
        )

    diag = v30_arms.v30_diagnostics(model)
    geom = v30_arms.v30_geometry_probe(model, geom_x)
    print(
        f"  [GEOM {canon}] Depth L3/L6/L9 muE="
        f"{geom['depth']['L3']['mue_pct']}/{geom['depth']['L6']['mue_pct']}/{geom['depth']['L9']['mue_pct']}% "
        f"cos(L6,L9)={geom['cross_cos']['L6_L9']:+.3f} | "
        f"Sem L6 agree={geom['semantic']['L6']['top1_agree_pct']}% uniq={geom['semantic']['L6']['uniq_top1_nobias']}/64 | "
        f"Sem L9 gate={geom['semantic']['L9']['gate_mean']:.4f} agree={geom['semantic']['L9']['top1_agree_pct']}%",
        flush=True,
    )

    nat = None
    benches = None
    if limit >= 50:
        t_ev = time.perf_counter()
        overwrite = v11_eval.overwrite_docs(bundle["tok"])
        nat = v11_eval.natural(
            model, bundle["val"], bundle["rare"], bundle["lengths"], device, bs=8, guard=True, overwrite=overwrite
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
            for bkey in BENCHMARK_KEYS:
                benches[bkey] = run_v26_rocm.benchmark_with_items(model, bkey, tasks[bkey], device, bs=16)
            print(
                f"  [BENCH {canon}] ARC={benches['arc']['acc']:.4f}/{benches['arc']['acc_norm']:.4f} "
                f"Hella={benches['hella']['acc']:.4f}/{benches['hella']['acc_norm']:.4f} "
                f"PIQA={benches['piqa']['acc']:.4f}/{benches['piqa']['acc_norm']:.4f} "
                f"LAMBADA={benches['lambada']['exact']:.4f} HE={benches['human']['bpb']:.4f} "
                f"MBPP={benches['mbpp']['bpb']:.4f} ({time.perf_counter() - t_b:.1f}s)",
                flush=True,
            )

    if save_ckpt is not None:
        _atomic_torch_save(
            dict(
                arm=canon,
                flags=sorted(flags),
                seed=seed,
                mib=mib,
                steps=limit,
                total_steps=total_steps,
                schedule_sha=sched.sha256,
                swa=swa_report,
                state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            ),
            save_ckpt,
        )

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
        contract=contract,
        seed=seed,
        mib=mib,
        engine=engine,
        steps=limit,
        total_steps=total_steps,
        tokens=total_toks,
        train_seconds=round(train_s, 2),
        steady_tok_s=round(steady_tps, 2),
        median_step_ms=round(med_ms, 2),
        max_step_ms=round(max_step_ms, 2),
        peak_alloc_gib=round(peak_alloc, 3),
        peak_reserved_gib=round(peak_res, 3),
        last_ce=round(last_ce, 6),
        last_loss=round(last_loss, 6),
        last_gnorm=round(last_gnorm, 5),
        min_expert_count=min_exp_count,
        moe_bias_ranges=moe_bias_ranges,
        probe_curve=probe_curve,
        sr_trace=sr_trace,
        swa=swa_report,
        diagnostics=diag,
        geometry=geom,
        natural=nat,
        benchmarks=benches,
    )

    del runner, opt, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Kora v3.0 (Wave 14) 103.8M Local ROCm Arena Runner")
    parser.add_argument("--mib", type=int, choices=(64, 256, 512), default=256)
    parser.add_argument("--seed", type=int, default=v30_arms.SEED)
    parser.add_argument("--steps", type=int, default=None, help="Cap training steps while preserving full LR horizon")
    parser.add_argument("--arms", nargs="+", required=True, help="List of Kora v3.0 arms, aliases, or CUSTOM:... specs")
    parser.add_argument("--engine", choices=("pass3", "eager", "pass4"), default="pass3")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--micro-b", type=int, choices=(1, 2, 3, 4, 6, 12), default=6)
    parser.add_argument("--base-key", type=str, default="V27_Base", help="Reference arm key for paired bootstrap & erosion")
    parser.add_argument("--import-base-from", type=Path, default=None, help="Optional prior results.json to import base")
    parser.add_argument("--benchmarks", action="store_true", help="Run all 6 downstream benchmarks (ARC/Hella/PIQA/LAMBADA/HE/MBPP)")
    parser.add_argument("--save-ckpts", action="store_true", help="Save final .pt weights per arm")
    parser.add_argument("--resume", action="store_true", help="Enable strict mid-run checkpoint save/resume per arm")
    parser.add_argument("--checkpoint-every", type=int, default=500, help="Mid-run resume checkpoint interval")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for results.json and checkpoints")
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--plan-only", action="store_true", help="Inspect compatibility, census & resume contract on CPU without training")
    args = parser.parse_args(argv)

    torch.set_num_threads(2)

    if args.plan_only:
        plans = []
        for tok in args.arms:
            canon, flags = v30_arms.resolve_v30_arm(tok)
            m = v30_arms.build_v30_model(tok, seed=args.seed)
            opt = v30_optim.build_v30_optimizer(m, torch.device("cpu"))
            plans.append(
                dict(
                    arm=canon,
                    token=tok,
                    census=v30_arms.v30_census(m),
                    muon_tensors=sum(len(g["params"]) for g in opt.muon.param_groups),
                    compatibility=pass4_compatibility(flags),
                )
            )
            del m, opt
        print(json.dumps(plans, indent=2), flush=True)
        return

    dev_name = ("cuda" if args.engine in ("pass3", "pass4") else "cpu") if args.device == "auto" else args.device
    if args.engine == "pass3" and dev_name != "cuda":
        raise ValueError("--engine pass3 requires --device cuda (use --engine eager --device cpu for CPU)")
    if args.engine == "pass4":
        summary = [pass4_compatibility(v30_arms.resolve_v30_arm(tok)[1]) for tok in args.arms]
        raise RuntimeError(
            "Pass 4 execution requires Wave 14 kernel hooks in Pass 4; run with --engine pass3 today.\n"
            + json.dumps(summary, indent=2)
        )

    device = torch.device(dev_name)
    if device.type == "cuda":
        p = _load_pass3_modules()
        dev_info = p.p3.prepare_device(cap=13.5)
        if args.engine == "pass3":
            p.p3_hip.qualified_path()
    else:
        dev_info = dict(device="cpu", torch=str(torch.__version__))

    import run_v26_rocm

    bundle = load_v30_arena_data(args.mib, args.seed)
    geom_x = build_val_geom_batch(bundle, ctx=512)
    args.out.mkdir(parents=True, exist_ok=True)
    res_path = args.out / "results.json"

    if res_path.exists():
        archive = json.loads(res_path.read_text(encoding="utf-8"))
        # Strict archive-level contract check
        for k, expected in (
            ("mib", args.mib),
            ("seed", args.seed),
            ("schedule_sha", bundle["sched"].sha256),
            ("engine", args.engine),
        ):
            if k in archive and archive[k] != expected:
                raise ValueError(
                    f"Output directory {args.out} archive mismatch on {k}: "
                    f"saved={archive[k]!r} != requested={expected!r}. Choose a separate --out directory."
                )
    else:
        archive = dict(
            device=dev_info,
            engine=args.engine,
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
        if prior.get("schedule_sha") == bundle["sched"].sha256:
            prior_arms = prior.get("arms", {})
            src_key = None
            if args.base_key in prior_arms:
                src_key = args.base_key
            elif args.base_key == "V27_Base" and "V27_J3_D1_D2_D3_D4" in prior_arms:
                src_key = "V27_J3_D1_D2_D3_D4"
            if src_key is not None:
                archive["arms"][args.base_key] = prior_arms[src_key]
                print(
                    f"Imported exact matching baseline {src_key} as {args.base_key} from {args.import_base_from.name}",
                    flush=True,
                )

    resume_dir = (args.out / "resume_ckpts") if args.resume else None
    for arm_tok in args.arms:
        canon, flags = v30_arms.resolve_v30_arm(arm_tok)
        key = canon if args.seed == v30_arms.SEED else f"{canon}_s{args.seed}"
        limit = bundle["sched"].steps if args.steps is None else min(bundle["sched"].steps, args.steps)
        if key in archive["arms"] and args.steps is None:
            existing = archive["arms"][key]
            if "contract" in existing:
                expected_c = build_resume_contract(
                    arm=canon,
                    flags=flags,
                    seed=args.seed,
                    mib=args.mib,
                    steps=limit,
                    total_steps=bundle["sched"].steps,
                    schedule_sha=bundle["sched"].sha256,
                    engine=args.engine,
                    micro_b=args.micro_b,
                    accum=12 // args.micro_b,
                )
                verify_resume_contract(existing["contract"], expected_c)
            print(f"SKIP already completed (contract verified): {key}", flush=True)
            continue

        ckpt_p = (args.out / f"{key}.pt") if args.save_ckpts else None
        rec = run_one_arm(
            arm_tok,
            bundle,
            geom_x,
            engine=args.engine,
            device=device,
            mib=args.mib,
            seed=args.seed,
            micro_b=args.micro_b,
            max_steps=args.steps,
            do_benchmarks=args.benchmarks,
            save_ckpt=ckpt_p,
            resume_dir=resume_dir,
            checkpoint_every=(args.checkpoint_every if args.resume else 0),
            log_every=args.log_every,
        )
        archive["arms"][key] = rec

        bk = (
            args.base_key
            if args.base_key in archive["arms"]
            else (f"{args.base_key}_s{args.seed}" if f"{args.base_key}_s{args.seed}" in archive["arms"] else None)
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

        _atomic_json_write(archive, res_path)

    print("\n================ WAVE 14 KORA V3.0 SUMMARY ================", flush=True)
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
                f"{ak:26s} Mix={mix:.5f} ({dm:+.5f}{pb_s}{er_s}) "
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
                f"{ak:26s} SMOKE ce={r.get('last_ce', 0):.5f} gnorm={r['last_gnorm']:.4f} "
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
