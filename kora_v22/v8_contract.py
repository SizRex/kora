"""Local and remote arena contract. Importing it never loads a network client."""
import argparse
import hashlib
from pathlib import Path
import re


NAMES = ("B0_KoraV21", "B1_mHC2_CanonNoGate", "B2_mHC4_Sinkhorn",
         "B3_ReLU2_FFN", "B4_UNet_ValRes", "B5_KoraV22_Ultra")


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


PAYLOAD = ("v8_contract.py", "v8_models.py", "v8_core.py", "v8_semantic.py",
           "v8_frontier.py", "v8_cache.py", "v8_optim.py", "v8_costs.py",
           "v8_data.py", "v8_bayes_guard.py", "v8_eval.py", "v8_plots.py",
           "pilot_v8_kora_v22.py")
PLOTS = tuple(f"v8_{name}{suffix}.png" for name in ("bpb", "efficiency", "bayes_guard", "draft", "benchmarks")
              for suffix in ("", "_dark"))
REPORTS = ("state.json", "manifest.json", "results.json", "bootstrap.json", "costs.csv", *PLOTS)
LOCAL = ("run_v8_kora_v22.py", "check_v8_cpu.py", "README.md", "costs.csv", "requirements-cpu.txt",
         "audit_driver.py", "audit_models.py", "audit_protocol.py", "check_v8_native.py",
         "native_cpu.cmd", "a5_models.py", "a5_frontier.py", "a5_manifest.json",
         "audit_reference.py", "audit_ultra.py")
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
    p.add_argument("--models", nargs="+", help="B0 B1 B2 B3 B4 B5, or a subset")
    p.add_argument("--reuse-data-from", type=checked_reuse, default="/content/shared_cache_v7")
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
