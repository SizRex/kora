"""Shared Wave 10/11 output, provenance, resume and paired-comparison contract."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for dependency in (HERE.parent / "kora_v25", HERE / "rocm_pass3"):
    if str(dependency) not in sys.path:
        sys.path.insert(0, str(dependency))

import arena_cache
import bench_rocm_pass3 as be
import rocm_fast_pass3 as fast
import rocm_kernels_pass3 as hip
import v11_data as data
import v26_arms

# Historical results lack document IDs and code hashes. Only these immutable LF blobs
# may enter via the explicit import route, never as an ordinary resumable directory.
WAVE10_EXPORTS = {
    "b548bd2b16b2286f3849a414110316075241fc8975c449e3b3b57031ef1482ce",
    "faaeaba1599230037b49cb91837594d1f9bc6123fc1755d8d2ccfc8d31c5fca5",
}
IDENTITY = ("mib", "seed", "schedule_sha", "cache_digest", "steps_total", "tokens_total")


def result_key(name, seed):
    return name if seed == v26_arms.SEED else f"{name}_s{seed}"


def fingerprint():
    names = ("arena_run.py", "run_v26_rocm.py", "run_v27_rocm.py", "v26_arms.py",
             "v27_arms.py", "v26_optim.py", "v27_optim.py")
    return hip.sha(
        json.dumps(
            {name: hip.sha((HERE / name).read_bytes().replace(b"\r\n", b"\n")) for name in names},
            sort_keys=True,
        ).encode()
    )


def make_contract(args, bundle, version, base_key):
    s = bundle["sched"]
    limit = s.steps if args.steps is None else args.steps
    if not 1 <= limit <= s.steps:
        raise ValueError(f"--steps must be in [1, {s.steps}]")
    if limit < 50 and args.benchmarks:
        raise ValueError("--benchmarks needs at least 50 steps. Use a separate smoke directory.")
    return dict(schema=1, runner_version=version, source_sha256=fingerprint(),
                mib=args.mib, seed=args.seed, schedule_sha=s.sha256, cache_digest=bundle["cache_digest"],
                steps_total=s.steps, tokens_total=int(s.tokens), steps_requested=limit,
                tokens_requested=int(s.valid[:limit].sum()), base_key=base_key,
                benchmarks=data.BENCH_COUNTS if args.benchmarks else {},
                validation_ids=bundle["validation_ids"], tokenizer_sha=bundle["meta"]["tokenizer_sha"],
                engine=dict(sha256=hip.engine_hash(), build_id=hip.build_id(), preset="p3", micro_b=6,
                            accum=2, context=1024, cap_gib=13.5, torch=str(torch.__version__),
                            hip=torch.version.hip, python=sys.version.split()[0], numpy=np.__version__,
                            tokenizers=importlib.metadata.version("tokenizers")))


def expected_bytes(bundle):
    lengths = bundle["lengths"]
    return {k: np.asarray([(lengths[doc].sum(), lengths[doc[data.repeats(doc, bundle["rare"])]].sum())
                           for doc in docs]) for k, docs in bundle["val"].items()}


def same_fields(actual, expected, fields, label):
    if not isinstance(actual, dict):
        raise ValueError(f"{label}: missing contract. Use a fresh --out directory.")
    for field in fields:
        if field not in actual or actual[field] != expected[field]:
            raise ValueError(f"{label}: incompatible {field}. Use a fresh --out directory.")


def validate_natural(nat, contract, counts):
    if not isinstance(nat, dict) or nat.get("document_ids") != contract["validation_ids"]:
        raise ValueError("Missing or reordered validation document IDs")
    for domain, expected in counts.items():
        rec = nat["domains"][domain]
        rows = np.asarray(rec["by_document"], np.float64)
        if (rows.shape != (len(expected), 4) or not np.isfinite(rows).all() or (rows < 0).any()
                or not np.array_equal(rows[:, 1::2], expected)):
            raise ValueError(f"{domain}: incompatible document order or byte denominators")
        total = rows.sum(axis=0)
        for col, metric in ((0, "bpb"), (2, "rare_bpb")):
            if total[col + 1] <= 0 or not math.isclose(total[col] / total[col + 1], rec[metric], abs_tol=1e-12):
                raise ValueError(f"{domain}: inconsistent {metric}")
    for domain_metric, mix_metric in (("bpb", "weighted_bpb"), ("rare_bpb", "rare_bpb")):
        mean = sum(nat["domains"][d][domain_metric] * w / 100 for d, w in data.MIX.items())
        if not math.isclose(mean, nat[mix_metric], abs_tol=1e-12):
            raise ValueError(f"inconsistent {mix_metric}")


def validate_row(key, row, contract, counts, resolve, *, imported=False):
    """Validate a complete arm against the current data, never just the output filename."""
    if not isinstance(row, dict):
        raise ValueError(f"{key}: missing arm")
    canon, flags = resolve(row["arm"])
    # The Wave 10 spelling CUSTOM:j3 resolves to V27_J3 in the newer runner.
    token_resolver = v26_arms.resolve_v26_arm if imported and canon == "V26_J3" else resolve
    if (result_key(canon, contract["seed"]) != key or canon != row["arm"]
            or token_resolver(row["token"]) != (canon, flags) or row.get("flags") != sorted(flags)):
        raise ValueError(f"{key}: incompatible arm, token or flags")
    expected = dict(seed=contract["seed"], steps=contract["steps_requested"],
                    total_steps=contract["steps_total"], tokens=contract["tokens_requested"])
    same_fields(row, expected, expected, key)
    if row["steps"] >= 50:
        validate_natural(row["natural"], contract, counts)
    elif row.get("natural") is not None:
        raise ValueError(f"{key}: unexpected smoke evaluation")
    if row["steps"] >= 100:
        grid = sorted({round(i * row["steps"] / 10) for i in range(11)})
        if [p["step"] for p in row["probe_curve"]] != grid or any(
                not math.isfinite(p["mix_bpb"]) for p in row["probe_curve"]):
            raise ValueError(f"{key}: incomplete probe curve")
    benches = row.get("benchmarks") or {}
    if {task: rec["n"] for task, rec in benches.items()} != contract["benchmarks"]:
        raise ValueError(f"{key}: benchmark inventory or item counts differ")
    for task, rec in benches.items():
        if task in ("human", "mbpp"):
            if not math.isfinite(rec["bpb"]):
                raise ValueError(f"{key}: nonfinite {task} BPB")
            continue
        for metric in (("exact",) if task == "lambada" else ("acc", "acc_norm")):
            bits = rec["paired_correct"][metric]
            values = [bits] if task == "lambada" else [bits["mix"], bits["base_only"]]
            if (any(len(x) != rec["n"] or set(x) - {"0", "1"} for x in values)
                    or not math.isclose(values[0].count("1") / rec["n"], rec[metric], abs_tol=1e-12)):
                raise ValueError(f"{key}: invalid {task} {metric} item data")
    for field in ("steady_tok_s", "peak_reserved_gib", "last_loss", "last_gnorm", "median_step_ms"):
        if not math.isfinite(row[field]):
            raise ValueError(f"{key}: nonfinite {field}")


def read_base(path, contract, counts, resolve):
    payload = path.read_bytes().replace(b"\r\n", b"\n")
    digest = hip.sha(payload)
    prior = json.loads(payload)
    same_fields(prior, contract, IDENTITY, "import")
    key = contract["base_key"]
    if key not in prior.get("arms", {}):
        raise ValueError(f"Imported archive lacks the requested baseline {key}")
    row = prior["arms"][key]
    if digest in WAVE10_EXPORTS:
        # Only the anchored cache can supply IDs missing from a historical export.
        if contract["cache_digest"] != arena_cache.CACHE_SHA or contract["seed"] != 4829:
            raise ValueError("Historical import requires the pinned cache and seed 4829")
        row["natural"]["document_ids"] = contract["validation_ids"]
        origin = "archived-wave10"
    else:
        fields = contract.keys() - {"runner_version", "base_key"}
        same_fields(prior.get("contract"), contract, fields, "import")
        origin = prior["contract"]["runner_version"]
        if origin not in ("v26", contract["runner_version"]):
            raise ValueError("Incompatible baseline runner")
    validate_row(key, row, contract, counts, resolve, imported=True)
    return row, dict(key=key, archive_sha256=digest, origin=origin)


def checkpoint_hash(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing evaluation weights {path}. Use a fresh --out directory.")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def open_archive(args, contract, counts, resolve):
    path = args.out / "results.json"
    if path.exists():
        archive = json.loads(path.read_text(encoding="utf-8"))
        same_fields(archive, contract, (*IDENTITY, "base_key", "runner_version"), "resume")
        same_fields(archive.get("contract"), contract, contract, "resume")
        if contract["steps_requested"] != contract["steps_total"]:
            raise ValueError("Capped smoke outputs cannot be resumed. Use a new --out directory.")
        for key, row in archive["arms"].items():
            imported = key == archive.get("imported_base", {}).get("key")
            validate_row(key, row, contract, counts, resolve, imported=imported)
            if args.save_ckpts and not imported:
                if checkpoint_hash(args.out / f"{key}.pt") != row.get("checkpoint_sha256"):
                    raise ValueError(f"{key}: evaluation checkpoint digest mismatch")
    else:
        if args.out.exists() and any(args.out.iterdir()):
            raise ValueError("Nonempty --out without results.json. Use a fresh directory.")
        archive = {k: contract[k] for k in (*IDENTITY, "base_key", "runner_version")}
        archive.update(contract=contract, arms={}, argv=[], bootstrap_vs_base={}, erosion_vs_base={})
    if args.import_base_from is not None:
        row, provenance = read_base(args.import_base_from, contract, counts, resolve)
        key = contract["base_key"]
        if key in archive["arms"] and (
                archive.get("imported_base") != provenance or archive["arms"][key] != row):
            raise ValueError("Requested import would replace an existing baseline")
        archive["imported_base"] = provenance
        archive["arms"][key] = row
    return archive


def recompute(archive, bootstrap, erosion):
    arms, base_key = archive["arms"], archive["base_key"]
    archive["bootstrap_vs_base"] = {}
    archive["erosion_vs_base"] = {}
    base = arms.get(base_key)
    if not base or base.get("natural") is None:
        return
    for key, row in arms.items():
        if key == base_key or row.get("natural") is None:
            continue
        archive["bootstrap_vs_base"][key] = bootstrap(base["natural"], row["natural"])
        if erosion:
            er = erosion(base["probe_curve"], row["probe_curve"], archive["steps_total"])
            if er is not None:
                archive["erosion_vs_base"][key] = er


def summary(archive):
    base_key = archive["base_key"]
    print(f"\n{archive['runner_version']} summary (reference {base_key})")
    for key, row in archive["arms"].items():
        nat = row.get("natural")
        if nat:
            contrast = archive["bootstrap_vs_base"].get(key, {}).get("mix_bpb")
            delta = "reference" if key == base_key else "N/A"
            if contrast:
                wins = round(5000 * contrast["p_better"])
                delta = f"{contrast['delta']:+.5f} bootstrap wins={wins}/5000"
                er = archive["erosion_vs_base"].get(key)
                if er:
                    delta += f" erosion={er['erosion']:+.5f}"
            domains = " ".join(f"{d}={v['bpb']:.5f}" for d, v in nat["domains"].items())
            line = f"Mix={nat['weighted_bpb']:.5f} ({delta}) {domains} rare={nat['rare_bpb']:.5f}"
        else:
            line = f"SMOKE loss={row['last_loss']:.5f} gnorm={row['last_gnorm']:.4f} med_ms={row['median_step_ms']:.1f}"
        print(f"{key:26s} {line} tps={row['steady_tok_s']:,.0f} vram={row['peak_reserved_gib']:.3f} GiB", flush=True)


def save(path, archive):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(archive, out, allow_nan=False, separators=(",", ":"))
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def run(args, *, version, resolve, loader, train, bootstrap, erosion=None):
    if args.seed < 0 or args.seed >= 2**63 or args.log_every <= 0:
        raise ValueError("Choose a nonnegative 63-bit seed and positive --log-every")
    base_name = args.base_key or ("V26_J3" if version == "v27" else "V25_Base")
    if args.seed != v26_arms.SEED:
        base_name = base_name.removesuffix(f"_s{args.seed}")
    base_key = result_key(resolve(base_name)[0], args.seed)
    paired = args.paired or args.base_key is not None or args.import_base_from is not None
    requested = {result_key(resolve(t)[0], args.seed): t for t in args.arms}
    if len(requested) != len(args.arms):
        raise ValueError("Duplicate arm or alias in --arms")
    if paired and base_key not in requested and args.import_base_from is None and not (args.out / "results.json").exists():
        raise ValueError(f"Paired comparison requires {base_key}. Include it in --arms or use --import-base-from.")
    bundle = loader(args.mib, args.seed, args.cache_root)
    contract = make_contract(args, bundle, version, base_key)
    if paired and contract["steps_requested"] != contract["steps_total"]:
        raise ValueError("Paired comparisons require a full schedule. Omit --steps.")
    counts = expected_bytes(bundle)
    archive = open_archive(args, contract, counts, resolve)
    planned = requested.keys() | archive["arms"].keys()
    if paired and (base_key not in planned or len(planned) < 2):
        raise ValueError(f"Paired comparison requires {base_key} and at least one candidate")
    if any(resolve(t)[1] & {"p1", "p4"} for t in args.arms):
        v26_arms.build_kappa_table(bundle["cache_dir"] / "tokenizer.json")
    print(f"cache_digest={contract['cache_digest']} schedule_sha={contract['schedule_sha']} "
          f"steps={contract['steps_requested']} tokens={contract['tokens_requested']} "
          f"baseline={base_key if base_key in planned else 'N/A'}", flush=True)
    if args.preflight:
        print(f"PASS CPU preflight: {len(planned)} arms. No device opened or results written.")
        return
    archive["argv"].append(sys.argv[1:])
    pending = requested.keys() - archive["arms"].keys()
    if pending:
        be.training_guard("Champion", "p3", 6)
        archive["device"] = fast.prepare_device(cap=13.5)
    path = args.out / "results.json"
    for key, token in requested.items():
        if key in archive["arms"]:
            print(f"SKIP verified completed arm: {key}", flush=True)
            continue
        checkpoint = args.out / f"{key}.pt" if args.save_ckpts else None
        row = train(token, bundle, seed=args.seed, max_steps=args.steps, do_benchmarks=args.benchmarks,
                    save_ckpt=checkpoint, log_every=args.log_every)
        if row.get("natural") is not None:
            row["natural"]["document_ids"] = contract["validation_ids"]
        if checkpoint:
            row["checkpoint_sha256"] = checkpoint_hash(checkpoint)
        validate_row(key, row, contract, counts, resolve)
        archive["arms"][key] = row
        # A partial archive may resume after interruption. Never persist stale comparisons.
        archive["bootstrap_vs_base"] = {}
        archive["erosion_vs_base"] = {}
        save(path, archive)
    recompute(archive, bootstrap, erosion)
    if paired and not archive["bootstrap_vs_base"]:
        raise ValueError(f"No valid comparisons against {base_key}")
    save(path, archive)
    summary(archive)


def main(*, version, **options):
    parser = argparse.ArgumentParser(description=f"Kora {version} RX 7900 XTX ROCm Pass 3 arena", allow_abbrev=False)
    parser.add_argument("--mib", type=int, choices=(64, 256), default=64)
    parser.add_argument("--seed", type=int, default=v26_arms.SEED)
    parser.add_argument("--steps", type=int, help="Short smoke run. Use a separate output directory.")
    parser.add_argument("--arms", nargs="+", required=True, help="Named arms, canonical result keys or CUSTOM specs")
    parser.add_argument("--base-key", help="Require a comparison against this named reference")
    parser.add_argument("--paired", action="store_true", help="Fail unless the baseline and a candidate are present")
    parser.add_argument("--import-base-from", type=Path, help="Validated prior full results.json")
    parser.add_argument("--benchmarks", action="store_true", help="Run all six downstream benchmarks")
    parser.add_argument("--save-ckpts", action="store_true", help="Save weights for evaluation only")
    parser.add_argument("--preflight", action="store_true", help="Verify inputs and resume compatibility on CPU only")
    parser.add_argument("--out", type=Path, required=True, help="Directory for results.json")
    parser.add_argument("--log-every", type=int, default=200)
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    if args.preflight:
        torch.set_num_threads(2)
    try:
        run(args, version=version, **options)
    except (ValueError, KeyError, OSError, importlib.metadata.PackageNotFoundError) as exc:
        parser.error(str(exc))
