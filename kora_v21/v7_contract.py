"""Local and remote arena contract. Importing it never loads a network client."""
import argparse
import hashlib
from pathlib import Path
import re


NAMES = ("A0_LatinXOR", "A1_CanonConv", "A2_GatedAttn_QKNorm",
         "A3_mHC", "A4_MTP2", "A5_KoraV21_Combo")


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


PAYLOAD = ("v7_contract.py", "v7_models.py", "v7_core.py", "v7_semantic.py",
           "v7_frontier.py", "v7_cache.py", "v7_optim.py", "v7_costs.py",
           "v7_data.py", "v7_bayes_guard.py", "v7_eval.py", "v7_plots.py",
           "pilot_v7_kora_v21.py")
PLOTS = tuple(f"v7_{name}{suffix}.png" for name in ("bpb", "efficiency", "bayes_guard", "draft", "benchmarks")
              for suffix in ("", "_dark"))
REPORTS = ("state.json", "manifest.json", "results.json", "bootstrap.json", "costs.csv", *PLOTS)
LOCAL = ("run_v7_kora_v21.py", "check_v7_cpu.py", "README.md", "costs.csv", "requirements-cpu.txt",
         "audit_driver.py", "audit_models.py", "audit_protocol.py", "check_v7_native.py",
         "native_cpu.cmd")
TAG = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
REUSE = re.compile(r"/content/(?:shared_512m|shared_cache_v5[cd]|shared_cache_v[67]|(?:trimem|frontier|polish|v6|v7)_[a-zA-Z0-9_-]+)")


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
    p.add_argument("--models", nargs="+", help="A0 A1 A2 A3 A4 A5, or a subset")
    p.add_argument("--reuse-data-from", type=checked_reuse, default="/content/shared_cache_v6")
    p.add_argument("--mib", type=int, choices=(256, 512), default=256)
    p.add_argument("--seed", type=int, default=4829)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    return p


def check_arena(args):
    args.models = select_models(args.models)
    if not 0 <= args.seed < 2**63 or not 1 <= args.batch <= 64:
        raise ValueError("invalid seed or batch")
    return args


def pilot_argv(a, tag):
    return ["--run-id", checked_tag(tag), "--models", *a.models, "--mib", str(a.mib),
            "--batch", str(a.batch), "--seed", str(a.seed),
            "--reuse-data-from", checked_reuse(a.reuse_data_from),
            "--compile" if a.compile else "--no-compile"]
