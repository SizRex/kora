"""Local and remote arena contract. Importing it never loads a network client."""

import argparse
import hashlib
import re
from pathlib import Path

NAMES = (
    "M0_Dense_60M",
    "M1_MoE_107M_A60M",
    "M2_MoE_60M_A48M",
    "M3_Dense_107M",
)
REFERENCE = NAMES[0]
SPARSE = NAMES[1:3]
# Independent release targets: stored, route-adjusted, main matrix + Canon, train matrices.
EXPECTED = dict(
    zip(
        NAMES,
        (
            (60_310_672, 60_310_672, 119_924_866, 471_677_318),
            (107_496_592, 60_310_672, 119_924_866, 471_677_318),
            (60_310_672, 48_514_192, 96_331_906, 400_898_438),
            (107_496_592, 107_496_592, 214_296_706, 754_792_838),
        ),
        strict=True,
    )
)
EXPERTS, TOP_K = 12, 2
SITES = tuple(range(2, 10))
DENSE_WIDTHS = (2304,) * 8 + (2256,) * 4
ROUTED_WIDTHS = dict(zip(NAMES, (0, 576, 144, 0), strict=True))


def widths(name):
    if name == NAMES[3]:
        return tuple(v + 3840 for v in DENSE_WIDTHS)
    r = ROUTED_WIDTHS[name]
    n = TOP_K if name == NAMES[1] else EXPERTS
    return tuple(
        v - n * r - (48 if r and i == SITES[-1] else 0) if i in SITES else v
        for i, v in enumerate(DENSE_WIDTHS)
    )


def select_models(tokens):
    names = []
    for token in tokens if tokens is not None else NAMES:
        for value in token.split(","):
            match = next((name for name in NAMES if value in (name, name[:2])), None)
            if not match or match in names:
                raise ValueError(f"unknown or duplicate contender {value!r}")
            names.append(match)
    if not names:
        raise ValueError("empty model selection")
    return names


PAYLOAD = (
    "v10_contract.py",
    "v10_models.py",
    "v10_core.py",
    "v10_semantic.py",
    "v10_frontier.py",
    "v10_dispatch.py",
    "v10_moe.py",
    "v10_health.py",
    "v10_cache.py",
    "v10_optim.py",
    "v10_costs.py",
    "v10_data.py",
    "v10_bayes_guard.py",
    "v10_eval.py",
    "v10_plots.py",
    "pilot_v10_kora_moe.py",
)
PLOTS = tuple(
    f"v10_{name}{suffix}.png"
    for name in ("bpb", "efficiency", "moe_health", "draft", "benchmarks", "learning_curve")
    for suffix in ("", "_dark")
)
REPORTS = ("state.json", "manifest.json", "results.json", "bootstrap.json", "costs.csv", *PLOTS)
LOCAL = (
    "run_v10_kora_moe.py",
    "check_v10_cpu.py",
    "README.md",
    "costs.csv",
    "requirements-cpu.txt",
    "audit_driver.py",
    "audit_models.py",
    "audit_protocol.py",
    "check_v10_native.py",
    "check_v10_grouped.py",
    "check_v10_torch214.py",
    "audit_reference.py",
    "b3_manifest.json",
    "native_cpu.cmd",
    "audit_moe.py",
    "v10_compare.py",
)
TAG = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
REUSE = re.compile(
    r"/content/(?:shared_512m|shared_cache_v5[cd]|shared_cache_v[67]|(?:trimem|frontier|polish|v6|v7)_[a-zA-Z0-9_-]+)"
)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def source_sha(root):
    h = hashlib.sha256()
    for name in PAYLOAD:
        h.update(name.encode())
        h.update(bytes.fromhex(digest(Path(root) / name)))
    return h.hexdigest()


def checked_tag(value):
    if not TAG.fullmatch(value):
        raise argparse.ArgumentTypeError("invalid run tag")
    return value


def checked_reuse(value):
    if not REUSE.fullmatch(value):
        raise argparse.ArgumentTypeError("expected an approved data cache under /content")
    return value


def arena_options(p):
    p.add_argument("--models", nargs="+", help="M0 M1 M2 M3, or a subset")
    p.add_argument("--reuse-data-from", type=checked_reuse, default="/content/shared_cache_v7")
    p.add_argument("--mib", type=int, choices=(256, 512), default=256)
    p.add_argument("--seed", type=int, default=4829)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dispatch", choices=("auto", "grouped", "padded", "exact"), default="auto")
    return p


def check_arena(args):
    args.models = select_models(args.models)
    if not 0 <= args.seed < 2**63 or not 1 <= args.batch <= 64:
        raise ValueError("invalid seed or batch")
    if args.dispatch == "exact" and args.compile and any(name in SPARSE for name in args.models):
        raise ValueError("use --no-compile for exact ragged dispatch")
    return args


def pilot_argv(a, tag):
    return [
        "--run-id",
        checked_tag(tag),
        "--models",
        *a.models,
        "--mib",
        str(a.mib),
        "--batch",
        str(a.batch),
        "--seed",
        str(a.seed),
        "--reuse-data-from",
        checked_reuse(a.reuse_data_from),
        "--dispatch",
        a.dispatch,
        "--compile" if a.compile else "--no-compile",
    ]
