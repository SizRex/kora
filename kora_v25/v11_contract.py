"""Local and remote arena contract. Importing it never loads a network client."""

import argparse
import hashlib
import re
from pathlib import Path

NAMES = (
    "E0_MoE_Control",
    "E1_MoE_DS41_pRoPE",
    "E2_MoE_FastWeight",
    "E3_MoE_SWA3to1",
    "E4_MoE_NoMTP",
)
REFERENCE = NAMES[0]
UPGRADED = NAMES[1]
SPARSE = NAMES
# Stored, route-adjusted, square-SDPA main matrix + Canon, train matrices.
# The separate window-adjusted and legal-edge counts are in v11_costs.
EXPECTED = {
    NAMES[0]: (107_496_592, 60_310_672, 119_924_866, 471_677_318),
    NAMES[1]: (107_496_592, 60_310_672, 119_924_866, 471_677_318),
    NAMES[2]: (107_496_592, 60_310_672, 120_039_554, 472_068_998),
    NAMES[3]: (107_496_592, 60_310_672, 119_924_866, 471_677_318),
    NAMES[4]: (103_823_888, 56_637_968, 119_924_866, 376_256_902),
}
EXPERTS, TOP_K = 12, 2
SITES = tuple(range(2, 10))
DENSE_WIDTHS = (2304,) * 8 + (2256,) * 4
ROUTED_WIDTHS = dict.fromkeys(NAMES, 576)
WINDOW = 256
GLOBAL_LAYERS = (3, 7, 11)
LOCAL_LAYERS = tuple(i for i in range(12) if i not in GLOBAL_LAYERS)


def widths(name):
    r = ROUTED_WIDTHS[name]
    return tuple(
        v - TOP_K * r - (48 if i == SITES[-1] else 0) if i in SITES else v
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
    "v11_contract.py",
    "v11_models.py",
    "v11_timing.py",
    "v11_fast.py",
    "v11_core.py",
    "v11_semantic.py",
    "v11_frontier.py",
    "v11_dispatch.py",
    "v11_moe.py",
    "v11_health.py",
    "v11_cache.py",
    "v11_optim.py",
    "v11_costs.py",
    "v11_data.py",
    "v11_bayes_guard.py",
    "v11_eval.py",
    "v11_plots.py",
    "pilot_v11_kora_v3_moe_freeze.py",
)
PLOTS = tuple(
    f"v11_{name}{suffix}.png"
    for name in ("bpb", "efficiency", "moe_health", "draft", "benchmarks", "learning_curve", "wall_clock")
    for suffix in ("", "_dark")
)
REPORTS = ("state.json", "manifest.json", "results.json", "bootstrap.json", "costs.csv", "wall_clock.json", *PLOTS)
LOCAL = (
    "run_v11_kora_v3_moe_freeze.py",
    "v11_compare.py",
    "check_v11_cpu.py",
    "check_v11_native.py",
    "check_v11_flex28.py",
    "check_v11_grouped.py",
    "audit_models.py",
    "audit_optim.py",
    "audit_fast.py",
    "audit_windows.py",
    "audit_moe.py",
    "audit_training.py",
    "audit_driver.py",
    "audit_protocol.py",
    "audit_reference.py",
    "verify_v11.py",
    "README.md",
    "costs.csv",
    "requirements-cpu.txt",
    "native_cpu.cmd",
    "reference/archive.json",
    *(f"reference/v10_{name}.py" for name in
      ("cache", "contract", "core", "dispatch", "frontier", "models", "moe", "optim", "semantic")),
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
    p.add_argument("--models", nargs="+", help="E0 E1 E2 E3 E4, or a subset")
    p.add_argument("--reuse-data-from", type=checked_reuse, default="/content/shared_cache_v7")
    p.add_argument("--mib", type=int, choices=(256, 512), default=256)
    p.add_argument("--seed", type=int, default=4829)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dispatch", choices=("auto", "grouped", "tiled", "padded", "exact"), default="auto")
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
