"""Shared deployment protocol. Standard library only, no network on import."""
import argparse
import hashlib
from pathlib import Path
import re

NAMES = ("V0_KoraBase", "V1_LatinXOR", "V2_PosDelta", "V3_MobiusDelta",
         "V4_KoraV2", "V5_KoraV2_FoldedMobius")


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


PAYLOAD = ("v6_contract.py", "v6_models.py", "v6_core.py", "v6_semantic.py", "v6_delta.py",
           "v6_optim.py", "v6_costs.py", "v6_data.py", "v6_bayes_guard.py", "v6_eval.py",
           "v6_state_bench.py", "v6_plots.py", "pilot_v6_kora_v2.py")
PLOTS = ("v6_bpb.png", "v6_state.png", "v6_bayes_guard.png", "v6_efficiency.png")
REPORTS = ("state.json", "manifest.json", "results.json", "bootstrap.json", "costs.csv", *PLOTS)
LOCAL = ("run_v6_kora_v2.py", "check_v6_cpu.py", "README.md", "costs.csv")
TAG = re.compile(r"[a-zA-Z0-9_-]{1,64}")
REUSE = re.compile(r"/content/(?:shared_512m|shared_cache_v5[cd]|shared_cache_v6|(?:trimem|frontier|polish|v6)_[a-zA-Z0-9_-]+)")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def source_sha(root):
    h = hashlib.sha256()
    for name in PAYLOAD:
        h.update(name.encode())
        h.update(bytes.fromhex(digest(Path(root)/name)))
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
    p.add_argument("--models", nargs="+", help="V0 V1 V2 V3 V4 V5, or a subset")
    p.add_argument("--sem-mode", choices=("xor", "bilinear", "top2k", "base"),
                   help="override each selected model's semantic address mode")
    p.add_argument("--reuse-data-from", type=checked_reuse, default="/content/shared_cache_v5d")
    p.add_argument("--mib", type=int, choices=(256, 512), default=512)
    p.add_argument("--seed", type=int, default=4829)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--state-probe", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--probe-steps", type=int, default=96)
    p.add_argument("--probe-examples", type=int, default=48)
    return p


def check_arena(args):
    args.models = select_models(args.models)
    if not 0 <= args.seed < 2**63 or not 1 <= args.batch <= 64:
        raise ValueError("invalid seed or batch")
    if args.probe_steps < 1 or args.probe_examples < 2 or args.probe_examples % 2:
        raise ValueError("invalid state probe budget")
    return args


def pilot_argv(a, tag):
    result = ["--run-id", checked_tag(tag), "--models", *a.models, "--mib", str(a.mib),
              "--batch", str(a.batch), "--seed", str(a.seed),
              "--reuse-data-from", checked_reuse(a.reuse_data_from),
              "--compile" if a.compile else "--no-compile",
              "--state-probe" if a.state_probe else "--no-state-probe",
              "--probe-steps", str(a.probe_steps), "--probe-examples", str(a.probe_examples)]
    if a.sem_mode:
        result.extend(("--sem-mode", a.sem_mode))
    return result

