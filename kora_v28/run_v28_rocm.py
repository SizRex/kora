"""Kora v2.8 (Wave 12) Local RX 7900 XTX ROCm Pass 3 Runner for DepthRoute & SharedSemBank SIGReg.

Zero edits to kora_v2_local_lab/ or kora_v27_local/. Wraps V27Pass3Runner cleanly,
logs CE and SIGReg terms separately, computes paired 5,000-draw bootstraps & erosion vs BOTH
Kora v2.7 (0.97862) and Kora v2.6 (0.98640), and runs live post-training geometry audits on every arm.
"""

from __future__ import annotations

import argparse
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

os.environ.setdefault("KORA_CACHE_ONLY", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _sub in reversed(("kora_v28", "kora_v27", "kora_v27/rocm_pass3", "kora_v25",
                    "kora_v27_local", "kora_v26_local", "kora_v25_dream", "kora_v2_local_lab")):
    _p = _ROOT / _sub
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import attention_pass3 as p3_attn  # noqa: E402
import rocm_copy_pass3 as p3_copy  # noqa: E402
import rocm_fast as p2  # noqa: E402
import rocm_fast_pass3 as p3  # noqa: E402
import rocm_kernels_pass3 as p3_hip  # noqa: E402
import rocm_optim_pass3 as p3_optim  # noqa: E402
import rocm_trunk_pass3 as p3_trunk  # noqa: E402
import run_v26_rocm  # noqa: E402
import run_v27_rocm  # noqa: E402
import v11_core as core  # noqa: E402
import v11_eval  # noqa: E402
import v11_frontier as frontier  # noqa: E402
import v27_arms  # noqa: E402
import v27_optim  # noqa: E402
import v28_sigreg  # noqa: E402

BASE_V27_TOKEN = "CUSTOM:j3+d1+d2+d3+d4"


def bridge_v28(model, ids, rel, allowed, draws, labels, spec: v28_sigreg.SIGRegSpec):
    flags = model.v27_flags
    a, b = core.history_ids(ids, None)
    mem = p3_copy.static_memory(model.memory, a, b, ids, None if draws is None else draws[0])
    rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
    x = model.emb(ids)

    info = dict(semantic={}, depth={}, moe={}, address_replays=0)
    value0 = bank = None
    x = frontier.seed_streams(x, model.streams).contiguous()
    before = frontier.read_streams(x)
    sem_spheres = [] if spec.lam_sem > 0.0 else None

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
            if sem_spheres is not None:
                qa, qb = v28_sigreg.collect_sem_query_spheres(model.semantic[str(i)], h)
                sem_spheres.extend((qa, qb))
            detail = {}
            h = model.semantic[str(i)](h, detail, model.bank, None, str(i), None, ids, None)
            info["semantic"][str(i)] = detail
        x, value0, details, before = run_v27_rocm.bridge_body_v27(
            block, x, rope, allowed, i, value0, route, rel, h.contiguous(), before, flags
        )
        if details is not None:
            info["moe"][str(i)] = details

    h_lm = model.final(p3.backout(model, x, bank))
    draw = None if draws is None else draws[1]
    info["pointer"] = run_v26_rocm.pointer_pass3_v26(
        model.pointer, h_lm, ids, a, b, rel, labels, draw, tile=p3_copy.COPY_TILE
    )
    return h_lm, info, bank, sem_spheres


class V28Pass3Runner(run_v27_rocm.V27Pass3Runner):
    """V27Pass3Runner extended cleanly with training-only S1/S2 SIGReg hooks."""

    def __init__(self, model, opt, spec: v28_sigreg.SIGRegSpec, micro_b: int = 6, accum: int = 2):
        super().__init__(model, opt, micro_b=micro_b, accum=accum)
        self.spec = spec
        self.sigreg = v28_sigreg.MaskedSIGReg(knots=spec.knots, t_max=spec.t_max).to(model.emb.weight.device)
        self.last_sr = {}

    def _objective_v28(self, x, y, step_seed: int, anneal: float):
        model = self.model
        spec = self.spec
        bounds = p3_attn.spans(x)
        rel = (torch.arange(x.numel(), device=x.device) - bounds[:, 0]).view_as(x)
        allowed = p3.Packed(None, bounds)
        labels = y.masked_fill(y == core.BOS, -100)
        h, info, bank, sem_spheres = bridge_v28(model, x, rel, allowed, None, labels, spec)
        ce_loss, parts = p3_copy.linear_ce(
            h, model.emb.weight[: core.V], labels, info["pointer"], model.anchor_buf, model.c.z_loss, p3_copy.CE_TILE
        )
        total_loss = ce_loss
        valid_mask = (x != core.BOS).reshape(-1).float()
        sr_stats = {}

        lam_s = spec.lam_sem * anneal
        if lam_s > 0.0 and sem_spheres:
            q_stack = torch.cat(sem_spheres, dim=0)  # (24, N, 32)
            l_sem, pg_sem = self.sigreg(
                q_stack,
                valid_mask,
                num_slices=spec.slices_sem,
                floor=spec.floor_sem,
                step_seed=step_seed,
                salt=1,
                chunk=spec.sem_chunk,
                stride=spec.subsample_stride,
            )
            total_loss = total_loss + lam_s * l_sem
            sr_stats["pg_sem"] = pg_sem
            sr_stats["l_sem"] = l_sem.detach()

        lam_d = spec.lam_depth * anneal
        if lam_d > 0.0:
            idx_list = list(spec.depth_indices)
            d_stack = bank[:, :, idx_list, :].permute(2, 0, 1, 3).reshape(len(idx_list), -1, model.c.d)
            l_dep, pg_dep = self.sigreg(
                d_stack,
                valid_mask,
                num_slices=spec.slices_depth,
                floor=spec.floor_depth,
                step_seed=step_seed,
                salt=2,
                chunk=spec.depth_chunk,
                stride=spec.subsample_stride,
            )
            total_loss = total_loss + lam_d * l_dep
            sr_stats["pg_dep"] = pg_dep
            sr_stats["l_dep"] = l_dep.detach()

        info.update(loss_parts=parts, draft_losses=ce_loss.new_empty(0), sr_stats=sr_stats)
        return total_loss, ce_loss.detach(), info

    def step(self, x, y, step_1based: int, total_steps: int) -> tuple[float, float]:
        model, opt, flags = self.model, self.opt, self.flags
        progress = step_1based / total_steps
        lr_factor = v27_optim.schedule_factor_v27(step_1based, total_steps, flags)
        v27_optim.apply_v27_cooldown(model, opt, progress, lr_factor)
        anneal = v28_sigreg.tail_anneal_factor(progress, self.spec.anneal_start)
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
        total_ce = 0.0
        last_sr = {}
        try:
            for a_idx in range(self.accum):
                sl = slice(a_idx * self.micro_b, (a_idx + 1) * self.micro_b)
                keep = valid[sl]
                w_num = keep.sum()
                weight = w_num.double() / denom
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, ce_det, info = self._objective_v28(
                        x[sl], y[sl], step_seed=step_1based * self.accum + a_idx, anneal=anneal
                    )
                torch.cuda.synchronize()
                (loss * weight.float()).backward()
                torch.cuda.synchronize()
                total_ce = total_ce + ce_det.double() * weight
                last_sr = info.get("sr_stats", {})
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

        gr = self.route_clip.step_clip_(self.route_params)
        gt = self.trunk_clip.step_clip_(self.trunk_params)
        gnorm_t = torch.hypot(gr, gt)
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
        self.last_sr = last_sr
        return float(total_ce.item()), float(gnorm_t.item())

    def materialize_sr_stats(self) -> dict[str, float]:
        out = {}
        sr = self.last_sr
        if "pg_sem" in sr:
            pg = sr["pg_sem"]
            out["sr_sem_mean"] = float(pg.mean().item())
            out["sr_sem_max"] = float(pg.max().item())
            out["sr_sem_act"] = float((pg > self.spec.floor_sem).float().mean().item())
            out["l_sem"] = float(sr["l_sem"].item())
        if "pg_dep" in sr:
            pg = sr["pg_dep"]
            out["sr_dep_mean"] = float(pg.mean().item())
            out["sr_dep_max"] = float(pg.max().item())
            out["sr_dep_act"] = float((pg > self.spec.floor_depth).float().mean().item())
            out["l_dep"] = float(sr["l_dep"].item())
        return out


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


def run_one_v28_arm(
    arm_name: str,
    bundle: dict,
    geom_x: torch.Tensor,
    *,
    seed: int,
    max_steps: int | None,
    do_benchmarks: bool,
    save_ckpt: Path | None,
    log_every: int = 200,
) -> dict:
    dev = torch.device("cuda")
    spec = v28_sigreg.resolve_v28_arm(arm_name)
    tok_path = bundle["cache_dir"] / "tokenizer.json"
    model = v27_arms.build_v27_model(BASE_V27_TOKEN, seed=seed, tokenizer_path=tok_path).train().to(dev)
    opt = v27_optim.build_v27_optimizer(model, dev)
    runner = V28Pass3Runner(model, opt, spec, micro_b=6, accum=2)

    sched = bundle["sched"]
    total_steps = sched.steps
    limit = total_steps if max_steps is None else min(total_steps, max_steps)
    swa = v27_optim.HorizonCappedTriangularCPUSWA(total_steps)
    probe_obj = v11_eval.ValidationProbe(bundle["val"], bundle["lengths"], dev)
    eval_at = {round(i * limit / 10) for i in range(11)} if limit >= 100 else {0, limit}
    probe_curve = []
    sr_trace = []

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    print(f"\n=== [{arm_name}] spec={dataclasses.asdict(spec)} seed={seed} steps={limit}/{total_steps} ===", flush=True)

    def run_probe_clean(step_i: int, tag: str = ""):
        from v11_semantic import Semantic

        was_sem = {}
        for k, r in model.semantic.items():
            was_sem[k] = (r.scores, r.forward)
            r.scores = types.MethodType(Semantic.scores, r)
            r.forward = types.MethodType(Semantic.forward, r)
        try:
            res = probe_obj(model)
        finally:
            for k, (sc_fn, fw_fn) in was_sem.items():
                model.semantic[k].scores = sc_fn
                model.semantic[k].forward = fw_fn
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
                raise FloatingPointError(f"{arm_name} step {j + 1}: nonfinite loss={loss_v} gnorm={gnorm_v}")
            counts = torch.stack(list(runner.last_counts.values())).cpu()
            exp_valid = int(sched.valid[j])
            if counts.shape != (len(model.sites), 12) or not bool((counts.sum(-1) == 2 * exp_valid).all()):
                raise RuntimeError(f"{arm_name} step {j + 1}: lost expert assignment!")
            min_exp_count = min(min_exp_count, int(counts.min().item()))
            last_loss, last_gnorm = loss_v, gnorm_v
            total_toks += exp_valid
            if j >= warm_steps:
                steady_s += dt
                steady_toks += exp_valid
                max_step_ms = max(max_step_ms, dt_ms)
                step_ms_list.append(dt_ms)

            swa.maybe_record(model, j + 1)

            if (j + 1) in eval_at and limit >= 100:
                pr = run_probe_clean(j + 1, "mid" if j + 1 < limit else "final_raw")
                probe_curve.append(pr)
                sr_s = runner.materialize_sr_stats()
                if sr_s:
                    sr_trace.append(dict(step=j + 1, **{k: round(v, 5) for k, v in sr_s.items()}))
                doms = pr["domains"]
                sr_txt = ""
                if "sr_sem_mean" in sr_s:
                    sr_txt += f" SR_sem={sr_s['sr_sem_mean']:.4f}(max={sr_s['sr_sem_max']:.3f},act={sr_s['sr_sem_act']:.0%})"
                if "sr_dep_mean" in sr_s:
                    sr_txt += f" SR_dep={sr_s['sr_dep_mean']:.4f}(max={sr_s['sr_dep_max']:.3f},act={sr_s['sr_dep_act']:.0%})"
                print(
                    f"  [probe {j+1}/{limit}] mix={pr['mix_bpb']:.5f} en={doms['en']:.5f} "
                    f"cosmo={doms['cosmo']:.5f} code={doms['code']:.5f} wiki={doms['wiki']:.5f}{sr_txt}",
                    flush=True,
                )
            elif (j + 1) % log_every == 0 or j + 1 == limit or j == 0:
                cur_tps = (steady_toks / steady_s) if steady_s > 0 else (exp_valid / max(dt, 1e-6))
                sr_s = runner.materialize_sr_stats()
                sr_txt = ""
                if "sr_sem_mean" in sr_s:
                    sr_txt += f" sr_s={sr_s['sr_sem_mean']:.4f}"
                if "sr_dep_mean" in sr_s:
                    sr_txt += f" sr_d={sr_s['sr_dep_mean']:.4f}"
                print(
                    f"  step {j+1}/{limit} ce={loss_v:.5f} gnorm={gnorm_v:.4f}{sr_txt} "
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
    if limit == total_steps:
        raw_p = probe_curve[-1]["mix_bpb"] if probe_curve else probe_obj(model)["mix_bpb"]
        swa_report = swa.evaluate_and_gate(model, raw_p, lambda: probe_obj(model)["mix_bpb"])
        print(
            f"  [Tri-SWA gate] accepted={swa_report['accepted']} cand={swa_report['candidate']} "
            f"raw={swa_report['raw_bpb']:.5f} swa={swa_report['swa_bpb']:.5f}",
            flush=True,
        )

    diag = v27_arms.v27_diagnostics(model)
    geom = v28_sigreg.sigreg_geometry_probe(model, geom_x, core_mod=core, frontier_mod=frontier)
    print(
        f"  [GEOM {arm_name}] Depth L3/L6/L9 muE={geom['depth']['L3']['mue_pct']}/{geom['depth']['L6']['mue_pct']}/{geom['depth']['L9']['mue_pct']}% "
        f"cos(L6,L9)={geom['cross_cos']['L6_L9']:+.3f} | "
        f"Sem L6 agree={geom['semantic']['L6']['top1_agree_pct']}% uniq={geom['semantic']['L6']['uniq_top1_nobias']}/64 "
        f"SR={geom['semantic']['L6']['head_sr_mean']:.4f} | "
        f"Sem L9 gate={geom['semantic']['L9']['gate_mean']:.4f} agree={geom['semantic']['L9']['top1_agree_pct']}%",
        flush=True,
    )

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
            f"  [NATURAL {arm_name}] Mix={nat['weighted_bpb']:.5f} en={nat['domains']['en']['bpb']:.5f} "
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
                f"  [BENCH {arm_name}] ARC={benches['arc']['acc']:.4f}/{benches['arc']['acc_norm']:.4f} "
                f"Hella={benches['hella']['acc']:.4f}/{benches['hella']['acc_norm']:.4f} "
                f"PIQA={benches['piqa']['acc']:.4f}/{benches['piqa']['acc_norm']:.4f} "
                f"LAMBADA={benches['lambada']['exact']:.4f} HE={benches['human']['bpb']:.4f} "
                f"MBPP={benches['mbpp']['bpb']:.4f} ({time.perf_counter()-t_b:.1f}s)",
                flush=True,
            )

    if save_ckpt is not None:
        save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(arm=arm_name, spec=dataclasses.asdict(spec), seed=seed, state_dict=model.state_dict()), save_ckpt)

    result = dict(
        arm=arm_name,
        spec=dataclasses.asdict(spec),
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
        last_ce=round(last_loss, 6),
        last_gnorm=round(last_gnorm, 5),
        min_expert_count=min_exp_count,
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
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description="Kora v2.8 (Wave 12) Local RX 7900 XTX SIGReg Arena")
    parser.add_argument("--mib", type=int, choices=(64, 256), default=256)
    parser.add_argument("--seed", type=int, default=v27_arms.SEED)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--arms", nargs="+", required=True)
    default_v27 = _ROOT / "benchmarks" / "kora_v27_wave10_11" / "wave11_256m_17arms_results.json"
    if not default_v27.is_file():
        default_v27 = _ROOT / "kora_v27_local" / "run_w11_256m" / "results.json"
    parser.add_argument("--import-v27-from", type=Path, default=default_v27)
    parser.add_argument("--benchmarks", action="store_true")
    parser.add_argument("--save-ckpts", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log-every", type=int, default=200)
    args = parser.parse_args()

    dev_info = p3.prepare_device(cap=13.5)
    p3_hip.qualified_path()
    bundle = run_v26_rocm.load_arena_data(args.mib, args.seed)
    geom_x = build_val_geom_batch(bundle, ctx=512)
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
            bootstrap_vs_v27={},
            bootstrap_vs_v26={},
            erosion_vs_v26={},
            erosion_vs_v27={},
        )

    if args.import_v27_from is not None and args.import_v27_from.exists():
        prior = json.loads(args.import_v27_from.read_text(encoding="utf-8"))
        if prior.get("schedule_sha") == bundle["sched"].sha256:
            for ref_key in ("V26_J3", "V27_J3_D1_D2_D3_D4"):
                if ref_key in prior.get("arms", {}) and ref_key not in archive["arms"]:
                    archive["arms"][ref_key] = prior["arms"][ref_key]
                    print(f"Imported exact matching baseline {ref_key}", flush=True)

    for arm_name in args.arms:
        key = arm_name if args.seed == v27_arms.SEED else f"{arm_name}_s{args.seed}"
        if key in archive["arms"] and args.steps is None:
            print(f"SKIP already completed: {key}", flush=True)
            continue
        ckpt_p = (args.out / f"{key}.pt") if args.save_ckpts else None
        rec = run_one_v28_arm(
            arm_name,
            bundle,
            geom_x,
            seed=args.seed,
            max_steps=args.steps,
            do_benchmarks=args.benchmarks,
            save_ckpt=ckpt_p,
            log_every=args.log_every,
        )
        archive["arms"][key] = rec

        for ref_k, boot_dict, er_dict in (
            ("V27_J3_D1_D2_D3_D4", archive["bootstrap_vs_v27"], archive["erosion_vs_v27"]),
            ("V26_J3", archive["bootstrap_vs_v26"], archive["erosion_vs_v26"]),
        ):
            rk = ref_k if ref_k in archive["arms"] else (f"{ref_k}_s{args.seed}" if f"{ref_k}_s{args.seed}" in archive["arms"] else None)
            if rk and archive["arms"][rk].get("natural") is not None:
                base_nat = archive["arms"][rk]["natural"]
                base_curve = archive["arms"][rk].get("probe_curve", [])
                for ak, arec in archive["arms"].items():
                    if ak != rk and arec.get("natural") is not None:
                        boot_dict[ak] = run_v26_rocm.paired_bootstrap_vs_base(base_nat, arec["natural"])
                        er = run_v27_rocm.erosion_metric(base_curve, arec.get("probe_curve", []), bundle["sched"].steps)
                        if er is not None:
                            er_dict[ak] = er

        tmp = res_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(archive, indent=2), encoding="utf-8")
        tmp.replace(res_path)

    print("\n================ WAVE 12 KORA V2.8 SIGREG SUMMARY ================", flush=True)
    v27_mix = archive["arms"].get("V27_J3_D1_D2_D3_D4", {}).get("natural", {}).get("weighted_bpb")
    for ak, r in archive["arms"].items():
        if r.get("natural"):
            mix = r["natural"]["weighted_bpb"]
            dv = (mix - v27_mix) if v27_mix is not None else 0.0
            pb = archive["bootstrap_vs_v27"].get(ak, {}).get("mix_bpb", {}).get("p_better")
            pb_s = f" p27={pb:.3f}" if pb is not None else ""
            er26 = archive["erosion_vs_v26"].get(ak)
            er_s = f" er26={er26['erosion']:+.5f}" if er26 else ""
            print(
                f"{ak:22s} Mix={mix:.5f} ({dv:+.5f}{pb_s}{er_s}) "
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
                f"{ak:22s} SMOKE ce={r.get('last_ce',0):.5f} gnorm={r['last_gnorm']:.4f} "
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
