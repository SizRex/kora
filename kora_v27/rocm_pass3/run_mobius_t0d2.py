"""CPU-first Kora qualification and explicit opt-in Windows ROCm runs. Run with -B."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
if __name__ == "__main__" and "--run-rocm" not in sys.argv[1:]:
    os.environ.update(HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    os.environ.setdefault("OMP_NUM_THREADS", "3")
    os.environ.setdefault("MKL_NUM_THREADS", "3")

import arena_cache
import mobius_and_t0d2 as M
import numpy as np
import torch
import v9_eval

HERE, ROOT = M.HERE, M.ROOT
F0, F5, F6, T0, VANILLA = M.F0, M.F5, M.F6, M.T0, M.VANILLA
arena, fast = M.arena, M.fast
ARCHIVE = ROOT / "benchmarks" / "kora_v23" / "t0_validation.json"
AUDIT = HERE / "work_pass3" / "audit_mobius_t0d2.json"
DOMAINS = (*arena.MIX, "wiki")
DRAWS = 5000
ALIASES = {"T0": T0, "F5": F5, "F6": F6, "F0": F0, "T0ref": VANILLA}
ALIASES.update({name: name for name in tuple(ALIASES.values())})


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="Full CPU qualification of all three arms and both schedules.")
    mode.add_argument("--check", action="store_true", help="CPU data and reference preflight only (the default).")
    mode.add_argument("--run-rocm", action="store_true", help="Explicitly train on the local gfx1100 after the arena is idle.")
    parser.add_argument("--models", nargs="+", choices=tuple(ALIASES), default=["T0", "F5", "F6"],
                        help="T0 is T0+D2. T0ref is a fresh same-stack v9 optimizer control.")
    parser.add_argument("--mib", type=int, choices=(64, 256), default=64)
    parser.add_argument("--seed", type=int, default=M.SEED)
    parser.add_argument("--micro-b", type=int, default=6)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--cache-root", "--cache", dest="cache", type=Path, default=arena_cache.cache_root())
    parser.add_argument("--out", type=Path)
    parser.add_argument("--f0", type=Path, help="Local arena results.json with the identical schedule.")
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="v9 results.json next to manifest.json.")
    parser.add_argument("--fast-rocm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exact-rocm", action="store_true")
    parser.add_argument("--benchmarks", action=argparse.BooleanOptionalAction, default=True,
                        help="Run all 6 cached downstream benchmarks (ARC-E, HellaSwag, PIQA, LAMBADA, HumanEval, MBPP).")
    parser.add_argument("--save-weights", action=argparse.BooleanOptionalAction, default=True,
                        help="Save BF16 model weights to <out>/<model>/model_bf16.pt.")
    parser.add_argument("--bench-bs", type=int, default=32)
    args = parser.parse_args(argv)
    args.models = [ALIASES[v] for v in args.models]
    if len(set(args.models)) != len(args.models):
        parser.error("duplicate model")
    if min(args.micro_b, args.accum) < 1 or args.micro_b * args.accum != 12:
        parser.error("the paired schedule requires micro-b times accum = 12")
    if not 0 <= args.seed < 2**63 or (args.exact_rocm and not args.fast_rocm):
        parser.error("invalid seed or conflicting ROCm options")
    if args.out is None:
        args.out = HERE / f"run_mobius_{args.mib}m"
    if args.audit and (args.seed != M.SEED or (args.micro_b, args.accum) != (6, 2)):
        parser.error("the published audit uses seed 4829 and B6 x 2")
    return args


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, obj):
    text = json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(text.encode("ascii"))
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    files = [HERE / name for name in ("local_arena.py", "rocm_fast.py", "rocm_ops.hip", "rocm_kernels.py",
                                      "mobius_and_t0d2.py", "run_mobius_t0d2.py")]
    files += [ROOT / "kora_v23" / name for name in ("v9_models.py", "v9_core.py", "v9_frontier.py",
                                                    "v9_optim.py", "v9_eval.py", "v9_data.py")]
    files += [ROOT / "kora_v2_frontier" / "v10_optim.py", ROOT / "kora_v21" / "v7_data.py"]
    return {path.name: sha(path) for path in files}


def load_data(args):
    tok, table, train, val, bench, rare, meta, digest = arena.load_local_cache(args.cache, args.mib)
    schedule = arena.v7_data.PackedSchedule(train, batch=12, context=1024, seed=args.seed)
    if args.seed == M.SEED and (schedule.sha256, schedule.steps, schedule.tokens) != arena_cache.SCHEDULES[args.mib]:
        raise ValueError(f"mismatched Wave 8 schedule: {schedule.sha256}")
    lengths = np.asarray(list(map(len, table)), np.int64)
    byte_counts = {k: [int(lengths[d].sum()) for d in val[k]] for k in DOMAINS}
    info = dict(mib=args.mib, seed=args.seed, batch=12, context=1024, cache_sha256=digest,
                schedule_sha256=schedule.sha256, steps=schedule.steps, tokens=int(schedule.tokens),
                train_bytes=sum(int(lengths[d].sum()) for docs in train.values() for d in docs),
                tokenizer_sha=meta["tokenizer_sha"], validation_hashes=meta["document_hashes"]["val"],
                held_out_documents={k: len(v) for k, v in byte_counts.items()})
    return dict(tok=tok, bench=bench, schedule=schedule, table=table, val=val, rare=rare, meta=meta, info=info,
                lengths=lengths, byte_counts=byte_counts, probe=arena.build_val_probe(val, table))


def normalized_domains(record, expected):
    """Unify arena nats with archived v9 [bits, bytes, rare bits, rare bytes]."""
    rows = {}
    for key in DOMAINS:
        d = record["domains"][key]
        if "per_doc_nats" in d:
            nats = np.asarray(d["per_doc_nats"], np.float64)
            sizes = np.asarray(d["per_doc_bytes"], np.float64)
        else:
            matrix = np.asarray(d["by_document"], np.float64)
            if matrix.shape != (len(expected[key]), 4):
                raise ValueError(f"{key} invalid v9 document schema")
            nats, sizes = matrix[:, 0] * math.log(2), matrix[:, 1]
        if (nats.shape != sizes.shape or not np.array_equal(sizes, expected[key])
                or not np.all(np.isfinite(nats) & (nats >= 0)) or not np.all(sizes > 0)):
            raise ValueError(f"{key} document identity, order, bytes or loss mismatch")
        bpb = float(nats.sum() / (math.log(2) * sizes.sum()))
        if not math.isclose(bpb, d["bpb"], rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"{key} inconsistent BPB or loss units")
        rows[key] = dict(d, bpb=bpb, docs=len(sizes), per_doc_nats=nats.tolist(),
                         per_doc_bytes=sizes.astype(np.int64).tolist())
    mix = sum(rows[k]["bpb"] * w / 100 for k, w in arena.MIX.items())
    if not math.isclose(mix, record["weighted_bpb"], rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("inconsistent weighted BPB")
    return rows


def archived_t0(args, data):
    manifest = read(args.archive.with_name("manifest.json"))
    r = read(args.archive)[VANILLA]
    for key in arena.v7_data.IDENTITY:
        if manifest[key] != data["meta"][key]:
            raise ValueError(f"archive and local 256 MiB generation differ in {key}")
    if (r["cost"]["params"] != 60310672 or r["train"]["schedule_sha"] != manifest["schedule_sha"]
            or r["train"]["tokens"] != manifest["train_tokens"]
            or r["train"]["optimizer"] != {"normuon": False, "cwd": False}):
        raise ValueError("unexpected T0 archive")
    same = manifest["schedule_sha"] == data["schedule"].sha256
    if args.mib == 256 and args.seed == manifest["seed"] and not same:
        raise ValueError("archived 256 MiB schedule mismatch")
    source = dict(path=args.archive.name, arm=VANILLA, source_sha=manifest["source_sha"],
                  schedule_sha256=manifest["schedule_sha"], cache_sha256=manifest["cache_sha256"],
                  seed=manifest["seed"], mib=manifest["mib"], weighted_bpb=r["weighted_bpb"],
                  same_schedule=same, same_execution_stack=False, paired_documents=True)
    return normalized_domains(r, data["byte_counts"]), source


def f0_reference(args, data):
    if args.f0 is None:
        return None
    content = read(args.f0)
    r = content.get(F0) or content.get("sustained_64_mib") or content
    if r.get("name") != F0:
        raise ValueError(f"{args.f0} lacks F0")
    _validate_schedule(r, data)
    expected = fast.fast_options(args.micro_b, exact=args.exact_rocm) if args.fast_rocm else fast.reference_options()
    if (r["train"]["settings"] != dataclasses.asdict(expected)
            or (r["train"]["micro_b"], r["train"]["accum"]) != (args.micro_b, args.accum)):
        raise ValueError(f"{args.f0} F0 execution settings differ from this run")
    source = dict(path=args.f0.name, arm=F0, weighted_bpb=r["weighted_bpb"],
                  schedule_sha256=r["train"]["schedule_sha256"], same_schedule=True,
                  paired_documents=True, seed=args.seed, mib=args.mib, settings=r["train"]["settings"])
    return normalized_domains(r, data["byte_counts"]), source


def protocol_fixture(data):
    """Use the Pass 1 recording only for CPU bootstrap I/O tests, never as a Pass 2 control."""
    path = ROOT / "benchmarks" / "kora_v2_local_64" / "f0_f4_results.json"
    payload = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(payload).hexdigest() != "5bd48ef4793f6e4b787a821d8ccfd8faed61bb6de2f94c8658e26a2e8b91b4a0":
        raise ValueError("unexpected historical 64 MiB Pass 1 recording")
    record = json.loads(payload)[F0]
    _validate_schedule(record, data)
    return normalized_domains(record, data["byte_counts"]), dict(
        arm=F0, weighted_bpb=record["weighted_bpb"], same_schedule=True, paired_documents=True,
        historical_pass=1, protocol_test_only=True)


def _validate_schedule(result, data):
    for key in ("seed", "schedule_sha256", "tokens", "steps"):
        if result["train"][key] != data["info"][key]:
            raise ValueError(f"{result['name']} has a different {key}")


def contrast(reference, candidate, seed):
    ref, source = reference
    for d in DOMAINS:
        if ref[d]["per_doc_bytes"] != candidate[d]["per_doc_bytes"]:
            raise ValueError("refusing unpaired document resampling")
    ci = arena.paired_bootstrap_mix(ref, candidate, draws=DRAWS, seed=seed)
    return dict(**ci, draws=DRAWS, seed=seed, unit="held-out document", mix=arena.MIX,
                sign="candidate minus reference, negative favors candidate",
                paired_training_schedule=source["same_schedule"],
                domain_delta={k: candidate[k]["bpb"] - ref[k]["bpb"] for k in DOMAINS})


def preflight(args, data):
    t0 = archived_t0(args, data)
    f0 = f0_reference(args, data)
    report = dict(data=data["info"], archived_T0=t0[1],
                  F0=f0[1] if f0 else {"action": "train F0 on this schedule unless already saved"})
    return report, t0, f0


@torch.no_grad()
def probe(model, windows, dev):
    if not model.vanilla and dev.type == "cuda":
        return arena.eval_probe(model, windows, dev)
    model.eval()
    domain = {}
    for key, items in windows.items():
        total = 0.0
        for start in range(0, len(items), 4):
            chunk = items[start:start+4]
            x = torch.as_tensor(np.stack([v[0] for v in chunk]), device=dev)
            y = torch.as_tensor(np.stack([v[1] for v in chunk]), device=dev)
            with M._amp(x):
                nll, _, _ = model.nll(x, y)
            total += float(nll.masked_fill(y < 0, 0).sum())
        domain[key] = total / (math.log(2) * sum(v[2] for v in items))
    model.train()
    return sum(arena.MIX[k] * domain[k] / 100 for k in arena.MIX), domain


def evaluate(model, data, dev):
    if model.vanilla:
        r = v9_eval.natural(model, data["val"], data["rare"], data["lengths"], dev, 4, guard=False)
    else:
        mix, rare, domains = arena.eval_full_domains(model, data["val"], data["table"], data["rare"], dev)
        r = dict(weighted_bpb=mix, rare_bpb=rare, domains=domains)
    return r["weighted_bpb"], r["rare_bpb"], normalized_domains(r, data["byte_counts"])


def evaluate_benchmarks(model, data, dev, bs=32):
    if "_bench_tasks" not in data:
        data["_bench_tasks"] = v9_eval.build_tasks(data["tok"], data["bench"])
    tasks = data["_bench_tasks"]
    ev = v9_eval if model.vanilla else arena.v11_eval
    started = time.perf_counter()
    out = {}
    for key in ("arc", "hella", "piqa", "lambada", "human", "mbpp"):
        out[key] = ev.benchmark(model, key, tasks[key], dev, bs=bs)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - started


def save_model_bf16(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    state = {
        k: (v.detach().to(dtype=torch.bfloat16, device="cpu") if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    torch.save(state, tmp)
    tmp.replace(path)


def _contract(args, data):
    return dict(data=data["info"], source_sha256=sources(), micro_b=args.micro_b, accum=args.accum,
                fast_rocm=args.fast_rocm, exact_rocm=args.exact_rocm, torch=str(torch.__version__),
                benchmarks=args.benchmarks, bench_bs=args.bench_bs, save_weights=args.save_weights)


def train_one(name, args, data, opts, contract, out=None):
    """Only invoked by --run-rocm. Keep the CPU preflight and dense evaluation separate."""
    gc.collect()
    dev = torch.device("cuda")
    schedule = data["schedule"]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = M.build_model(name, args.seed)
    leakage = M.audit_leakage(model)
    cost = M.accounting(model)
    model.to(dev).train()
    if not model.vanilla:
        model.configure_dispatch("tiled")
    opts = M.configure(model, opts)
    opt = M.optimizer(model)
    step = M.make_step(model, opt, args.micro_b, args.accum, opts)
    every = max(1, schedule.steps // 10)
    warm = min(20, schedule.steps - 1)
    warm_s = probe_s = 0.0
    mix, domain = probe(model, data["probe"], dev)
    history = [dict(step=0, tokens=0, seconds=0.0, mix_bpb=mix, domains=domain)]
    print(f"[{name}] {schedule.steps} steps, {schedule.tokens:,} valid targets, initial probe {mix:.6f}", flush=True)
    print(f"[{name}] {opts}", flush=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    streak = worst = totals = None
    with M.execution(model, opts):
        for i in range(schedule.steps):
            x, y = schedule.get(i, dev)
            loss, norm = step(x, y, arena.schedule_factor(i + 1, schedule.steps), schedule.x[i])
            if torch.is_tensor(norm):
                torch._assert_async(torch.isfinite(norm) & torch.isfinite(loss), "nonfinite step")
            if step.last_counts:
                c = torch.stack([step.last_counts[str(j)] for j in model.sites])
                if totals is None:
                    totals = torch.zeros_like(c)
                    streak = worst = c.new_zeros(len(c))
                totals.add_(c)
                # Refuse persistent collapse. Ignore small tails for this guard, never for accounting.
                if schedule.valid[i] >= 512:
                    cold = 4 * c.topk(2).values.sum(1) >= 3 * c.sum(1)
                    streak = (streak + 1) * cold
                    worst = torch.maximum(worst, streak)
                    torch._assert_async((worst < 8).all(), "persistent top-two collapse")
            if i + 1 == warm:
                torch.cuda.synchronize()
                warm_s = time.perf_counter() - start - probe_s
            if (i + 1) % every == 0 or i + 1 == schedule.steps:
                torch.cuda.synchronize()
                t = time.perf_counter()
                elapsed = t - start - probe_s
                mix, domain = probe(model, data["probe"], dev)
                if not all(math.isfinite(float(z)) for z in (loss, norm, mix, *domain.values())):
                    raise ArithmeticError(f"nonfinite training or validation at step {i+1}")
                tok = int(schedule.valid[:i+1].sum())
                history.append(dict(step=i+1, tokens=tok, seconds=elapsed, mix_bpb=mix, domains=domain,
                                    loss=float(loss), grad_norm_before_clip=float(norm)))
                print(f"[{name}] step {i+1}/{schedule.steps} loss={float(loss):.5f} norm={float(norm):.4f} "
                      f"probe={mix:.6f} valid_tok_s={tok / elapsed:.0f}", flush=True)
                torch.cuda.synchronize()
                probe_s += time.perf_counter() - t
    torch.cuda.synchronize()
    train_s = time.perf_counter() - start - probe_s
    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
    peak_resv = torch.cuda.max_memory_reserved() / 1024**3
    diag = {}
    if totals is not None:
        totals = totals.cpu()
        if not (totals.sum(-1) == schedule.tokens * M.K).all():
            raise RuntimeError("assignment loss")
        for idx, layer in enumerate(model.sites):
            diag[str(layer)] = dict(M._load_summary(totals[idx]), longest_collapse=int(worst[idx]))
        if name == F5:
            for a, b in M.PAIRS:
                site = model.layers[a].experts
                if site._pending is not None:
                    raise RuntimeError("incomplete pair commit")
                diag[f"{a}/{b}"] = M._load_summary(totals[model.sites.index(a)] + totals[model.sites.index(b)])
    opt.zero_grad(set_to_none=True)
    del step, opt
    started = time.perf_counter()
    mix, rare, domains = evaluate(model, data, dev)
    eval_s = time.perf_counter() - started
    weights_path = None
    if args.save_weights and out is not None:
        wp = out / name / "model_bf16.pt"
        save_model_bf16(model, wp)
        weights_path = str(wp)
        print(f"[{name}] saved BF16 weights -> {wp}", flush=True)
    benchmarks, bench_s = {}, 0.0
    if args.benchmarks:
        print(f"[{name}] running 6 downstream benchmarks (ARC-E, HellaSwag, PIQA, LAMBADA, HumanEval, MBPP)...", flush=True)
        benchmarks, bench_s = evaluate_benchmarks(model, data, dev, bs=args.bench_bs)
        print(
            f"[{name}] bench ({bench_s:.1f}s): "
            f"ARC-E={100*benchmarks['arc']['acc']:.2f}% "
            f"Hella={100*benchmarks['hella']['acc_norm']:.2f}% "
            f"PIQA={100*benchmarks['piqa']['acc']:.2f}% "
            f"LAMBADA={100*benchmarks['lambada']['exact']:.2f}% "
            f"HE={benchmarks['human']['bpb']:.4f} "
            f"MBPP={benchmarks['mbpp']['bpb']:.4f}",
            flush=True,
        )
    steady = (schedule.tokens - int(schedule.valid[:warm].sum())) / max(train_s - warm_s, 1.e-6)
    train = dict(tokens=int(schedule.tokens), steps=schedule.steps, schedule_sha256=schedule.sha256,
                 seed=args.seed, settings=dataclasses.asdict(opts), micro_b=args.micro_b, accum=args.accum,
                 seconds=train_s, steady_tok_s=steady, warmup_steps=warm, probe_seconds=probe_s,
                 eval_seconds=eval_s, bench_seconds=bench_s, peak_alloc_gib=peak_alloc, peak_resv_gib=peak_resv,
                 weights=weights_path, probes=history)
    print(f"[{name}] held-out Mix={mix:.6f} repeat-rare={rare:.6f} steady={steady:.0f} tok/s", flush=True)
    return dict(name=name, contract=contract, params=cost["stored_params"], cost=cost, leakage_cpu=leakage,
                weighted_bpb=mix, rare_bpb=rare, domains=domains, benchmarks=benchmarks, train=train, moe_diag=diag)


def save_comparisons(out, results, t0, f0, data):
    refs = {"archive_T0": t0}
    if f0 is not None:
        refs["F0"] = f0
    for name, tag in ((F0, "F0"), (VANILLA, "local_T0"), (T0, "local_T0_D2")):
        if name in results:
            r = results[name]
            refs[tag] = (normalized_domains(r, data["byte_counts"]),
                         dict(path=f"{name}/results.json", arm=name, same_schedule=True,
                              paired_documents=True, weighted_bpb=r["weighted_bpb"],
                              schedule_sha256=data["schedule"].sha256))
    comp = {}
    for name, r in results.items():
        normalized = normalized_domains(r, data["byte_counts"])
        for tag, ref in refs.items():
            if tag != "archive_T0" and name == ref[1]["arm"]:
                continue
            if tag == "local_T0_D2" and name not in (F0, F5, F6):
                continue
            comp[f"{name}_minus_{tag}"] = contrast(ref, normalized, data["info"]["seed"])
    report = dict(draws=DRAWS, references={k: v[1] for k, v in refs.items()}, comparisons=comp,
                  scope="Intervals describe paired documents, not seed or hardware uncertainty.")
    dump(out / "results.json", results)
    dump(out / "bootstrap.json", report)
    return report


def run(args, data, t0, f0):
    if not args.run_rocm or not torch.version.hip:
        raise RuntimeError("training requires --run-rocm in the local ROCm venv")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1100":
        raise RuntimeError("expected the local gfx1100 device")
    opts = fast.select_options(args.fast_rocm, args.micro_b, exact=args.exact_rocm)
    contract = _contract(args, data)
    out = args.out.resolve()
    # Do not let an extension run overwrite an existing arena or archive.
    identity = out / "mobius_run.json"
    if identity.is_file():
        if read(identity) != contract:
            raise ValueError("the output directory belongs to a different experiment")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("choose a new directory for the extension results")
    dump(identity, contract)
    results = {}
    for name in (F0, T0, VANILLA, F5, F6):
        path = out / name / "results.json"
        if path.is_file():
            r = read(path)
            if r["name"] != name or r["contract"] != contract:
                raise ValueError(f"{name} incompatible checkpoint")
            _validate_schedule(r, data)
            normalized_domains(r, data["byte_counts"])
            results[name] = r
    queue = list(args.models)
    if F0 not in results and (f0 is None or F0 in queue):
        queue = [F0] + [n for n in queue if n != F0]
    for name in queue:
        if name in results:
            print(f"[{name}] reusing verified local result", flush=True)
            continue
        r = train_one(name, args, data, opts, contract, out=out)
        _validate_schedule(r, data)
        dump(out / name / "results.json", r)
        results[name] = r
        save_comparisons(out, results, t0, f0, data)
    report = save_comparisons(out, results, t0, f0, data)
    for key, ci in report["comparisons"].items():
        print(f"{key} Mix BPB {ci['delta']:+.6f} 95% CI {ci['ci95']}", flush=True)



def audit_protocol(args, data):
    """Use real archives to test unit conversion, ordering, both budgets and CLI selection."""
    from tempfile import TemporaryDirectory
    pre, t0, f0 = preflight(args, data)
    if f0 is None:
        f0 = protocol_fixture(data)
        pre["F0"] = f0[1]
    if not np.allclose(list(contrast(t0, t0[0], args.seed)["ci95"]), [0., 0.], atol=0, rtol=0):
        raise AssertionError("self bootstrap")
    bad = dict(t0[0])
    sizes = list(bad["en"]["per_doc_bytes"])
    sizes[0] += 1
    bad["en"] = dict(bad["en"], per_doc_bytes=sizes)
    try:
        contrast(t0, bad, args.seed)
    except ValueError:
        pass
    else:
        raise AssertionError("unpaired documents accepted")
    argv = ["--mib", "256", "--cache", str(args.cache), "--archive", str(args.archive),
            "--models", "T0", "T0ref", "F5", "F6", "--fast-rocm"]
    big = arguments(argv)
    other = load_data(big)
    pre256, _, _ = preflight(big, other)
    if not pre256["archived_T0"]["same_schedule"] or pre["archived_T0"]["same_schedule"]:
        raise AssertionError("training schedule labels")
    if data["byte_counts"] != other["byte_counts"] or big.models != [T0, VANILLA, F5, F6]:
        raise AssertionError("cross-budget documents or alias resolution")
    del other
    # Round-trip a real F0 record. The temporary directory is private and removed on exit.
    with TemporaryDirectory(prefix="mobius_audit_", dir=HERE) as tmp:
        folder = Path(tmp)
        f0_result = dict(name=F0, train=dict(schedule_sha256=data["schedule"].sha256),
                         domains=f0[0], weighted_bpb=f0[1]["weighted_bpb"])
        dump(folder / F0 / "results.json", f0_result)
        result = read(folder / F0 / "results.json")
        written = save_comparisons(folder, {F0: result}, t0, f0, data)
        if read(folder / "bootstrap.json") != written or read(folder / "results.json") != {F0: result}:
            raise AssertionError("output schema round-trip")
    return dict(budget_64=pre, budget_256=pre256, draws=DRAWS, self_interval=[0., 0.],
                altered_byte_count_rejected=True, temporary_file_round_trip=True,
                diagnostic_F0_64_minus_archive_T0_256=written["comparisons"][F0 + "_minus_archive_T0"],
                diagnostic_only="Different training budgets. This is a bootstrap plumbing check.")


def audit_dense_runner(data):
    """Check the pointer-free v9 evaluator and optimizer-control wiring on CPU."""
    dev = torch.device("cpu")
    docs = {k: [v[0][:53], v[1][:71]] for k, v in data["val"].items()}
    long_doc = next(d for d in data["val"]["code"] if len(d) > 1024)
    docs["code"].append(long_doc[:1031])
    counts = {k: [int(data["lengths"][d].sum()) for d in v] for k, v in docs.items()}
    mini = dict(data, val=docs, byte_counts=counts)
    windows = arena.build_val_probe(docs, data["table"], max_windows_per_dom=1)
    short = {k: [(x[:80], y[:80], nb) for x, y, nb in v] for k, v in windows.items()}
    model = M.build_model(VANILLA)
    opt = M.optimizer(model)
    if getattr(opt, "sinkhorn", None) is not None or any(g["normuon"] or g["cwd"] for g in opt.muon.param_groups):
        raise AssertionError("incorrect local v9 optimizer control")
    native = M.configure(model, fast.fast_options())
    original = M.v9_core.chunked_ce, M.v9_optim.polar5
    with M.execution(model, native):
        bp, _ = probe(model, short, dev)
        with torch.no_grad():
            h = torch.randn(2, 9, 512)
            labels = torch.randint(0, M.v9_core.V, (2, 9))
            labels[1, 4:] = -100
            w = model.emb.weight[:M.v9_core.V]
            nll, _, penalty = fast.direct_ce(M.v9_core, h, w, labels, 9, False, 1.e-4)
            ref, _, z = original[0](h, w, labels, 9, False, z_loss=1.e-4)
            if not torch.equal(ref, nll) or not torch.equal(penalty, z):
                raise AssertionError("dense direct CE mismatch")
    if original != (M.v9_core.chunked_ce, M.v9_optim.polar5):
        raise AssertionError("leaked dense CE or optimizer override")
    val, _, rows = evaluate(model, mini, dev)
    if not math.isfinite(bp) or not math.isfinite(val):
        raise AssertionError("nonfinite CPU evaluator")
    return dict(local_reference=VANILLA, optimizer="v9 Muon + AdamW", probe_finite=True,
                documents=sum(len(r["per_doc_bytes"]) for r in rows.values()),
                continuation_window=True, direct_ce_max_abs=0., scoped_restoration=True,
                planned_dense_fast_options=dataclasses.asdict(native))


def audit_qualification(data):
    out = {}
    sample, _ = data["schedule"].get(0, torch.device("cpu"))
    for name in (F0, T0, F5, F6):
        print(f"CPU qualifying {name}", flush=True)
        model = M.build_model(name)
        row = dict(causality=M.audit_leakage(model), cost=M.audit_cost(model))
        if not model.vanilla:
            row["step_zero"] = M.initial_load(model, sample[:1])
        if name == T0:
            row["v9_parity"] = M.audit_t0(model)
        if name == F5:
            row["shared_pool"] = M.audit_pool(model)
        if name in (F5, F6):
            row["dispatch"] = M.audit_dispatch(model)
            if name == F5:
                row["return_dispatch"] = M.audit_dispatch(model, layer=9)
        out[name] = row
        del model
        gc.collect()
    if out[F0]["cost"]["muon_matrix_flops_update"] != out[F5]["cost"]["muon_matrix_flops_update"]:
        raise AssertionError("unequal physical polar work")
    return out


def audit(args):
    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("run --audit with the CPU-only .venv interpreter")
    before = sources()
    cpu_args = arguments(["--mib", "64", "--cache", str(args.cache), "--archive", str(args.archive)]
                         + (["--f0", str(args.f0)] if args.f0 else []))
    data = load_data(cpu_args)
    report = dict(cpu_only=True, gpu_executed=False, cloud_compute_units=0, torch=str(torch.__version__),
                  python=sys.version.split()[0], numpy=np.__version__, threads=torch.get_num_threads(),
                  visibility={k: os.environ[k] for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")},
                  seed=M.SEED, sources=before, protocol=audit_protocol(cpu_args, data),
                  signed=M.audit_signed(), dense_runner=audit_dense_runner(data),
                  models=audit_qualification(data))
    for name in M.ARMS:
        report["models"][name]["training"] = M.audit_training(name, data["schedule"])
        gc.collect()
    if before != sources() or torch.cuda.is_initialized():
        raise AssertionError("source changed or unexpected GPU initialization")
    report.update(passed=True, sources_unchanged=True, gpu_initialized=False)
    dump(AUDIT, report)
    print(f"CPU audit passed: {AUDIT}", flush=True)


def main(argv=None):
    args = arguments(argv)
    torch.set_num_threads(min(torch.get_num_threads(), 6) if args.run_rocm else 2)
    if args.audit:
        audit(args)
        return
    data = load_data(args)
    report, t0, f0 = preflight(args, data)
    print(json.dumps(report, indent=2, ensure_ascii=True), flush=True)
    if args.run_rocm:
        run(args, data, t0, f0)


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
