"""Shared KORA2 I/O, optimizer transactions and repeatable training runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import re
import sys
import time
import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROD = ROOT.parent / "kora_510m_prod"
if not (PROD / "model_510m.py").is_file():
    raise ImportError("Place kora_510m_prod next to kora_510m_posttrain")
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROD))
_BASE_SITE = Path(sys.base_prefix) / "Lib" / "site-packages"
if _BASE_SITE.is_dir() and str(_BASE_SITE) not in sys.path:
    sys.path.append(str(_BASE_SITE))
_IS_CUDA_CLI = ("--device=cuda" in sys.argv or any(
    flag == "--device" and value == "cuda" for flag, value in zip(sys.argv, sys.argv[1:])))
if not _IS_CUDA_CLI:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ.update({k: "" for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")})

import numpy as np
import torch

if not _IS_CUDA_CLI:
    torch.set_num_threads(2)

from _optim_math import ReferenceNorMuon
import blackwell_triton_ops as ops
from checkpoint_510m import (IncompatibleRun, atomic_json, atomic_write, capture_rng,
                             restore_rng, verified_load)
from config_510m import BOS, CU_PER_HOUR, EOS, IGNORE, SPECIAL, Config510M, mini_510m
from data_pack_510m import sha256_file
from model_510m import Kora510M
from optim_510m import partition

END = SPECIAL.index("<|end|>")
BUDGETS = {"stage2": 30.0, "stage3": 24.7, "stage4": 49.4}
CHECKPOINT_FORMAT = "kora-posttrain-v1"
NAME = re.compile(r"update-(\d+)-cycle-(\d+)-([0-9a-f]{64})\.pt")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def seed_all(seed, device="cpu", *, precision="fp32"):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.random.default_generator.manual_seed(seed)
    if str(device) == "cuda":
        torch.cuda.manual_seed(seed)
        allow_tf32 = precision != "fp32"
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32


def autocast_ctx(device, precision="fp32"):
    dev = torch.device(device)
    enabled = dev.type == "cuda" and precision == "bf16"
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled)


def resolve_runtime(args, *, default_checkpoint=True):
    device = getattr(args, "device", "cpu")
    precision = getattr(args, "precision", "auto")
    if precision == "auto":
        # Stage 4 enforces exact discrete MoE/SemBank rollout-to-replay parity (0 route flips,
        # <1e-4 logp diff); IEEE FP32 (allow_tf32=False) guarantees 0/7824 route flips at 13.5 GiB.
        if getattr(args, "stage", None) == "stage4":
            precision = "fp32"
        else:
            precision = "bf16" if device == "cuda" else "fp32"
    if device == "cpu" and precision != "fp32":
        raise ValueError("BF16 precision requires --device cuda")
    triton_flag = getattr(args, "blackwell_triton", None)
    if triton_flag is None:
        triton_flag = device == "cuda"
    if device == "cpu" and triton_flag:
        raise ValueError("--blackwell-triton requires --device cuda")
    ckpt_flag = getattr(args, "checkpoint_blocks", None)
    if ckpt_flag is None:
        ckpt_flag = device == "cuda" and default_checkpoint
    args.precision = precision
    args.blackwell_triton = bool(triton_flag)
    args.checkpoint_blocks = bool(ckpt_flag)
    return precision, args.blackwell_triton, args.checkpoint_blocks


def config_from(raw, *, blackwell_triton=False, checkpoint_blocks=False):
    options = dict(raw)
    valid = {f.name for f in fields(Config510M)}
    if set(options) - valid:
        raise ValueError("Unknown production config keys")
    for key in ("static_layers", "readers"):
        options[key] = tuple(options[key])
    # Post-training explicitly owns penalties, dropout and runtime kernel toggles.
    options.update(blackwell_triton=bool(blackwell_triton),
                   checkpoint_blocks=bool(checkpoint_blocks),
                   sigreg="off")
    return Config510M(**options)


def weights_digest(weights):
    """Stable identity independent of torch.save archive names and optimizer state."""
    h = hashlib.sha256()
    for name in sorted(weights):
        t = weights[name].detach().cpu().contiguous()
        h.update(json.dumps([name, list(t.shape), str(t.dtype)]).encode())
        h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


@dataclass
class Policy:
    model: Kora510M
    tokenizer_sha256: str | None
    source_sha256: str
    flash: torch.nn.Module | None = None
    lineage: tuple = ()
    flash_target_sha256: str | None = None
    precision: str = "fp32"

    @property
    def device(self):
        return self.model.emb.weight.device

    @property
    def flash_stale(self):
        if self.flash is None or self.flash_target_sha256 is None:
            return False
        return self.flash_target_sha256 != weights_digest(self.model.export_weights())

    def attach(self):
        from koraflash import KoraFlash
        if self.flash is None:
            self.flash = KoraFlash(self.model.c).to(self.device)
        return self.flash

    def bind_flash(self):
        if self.flash is not None:
            self.flash_target_sha256 = weights_digest(self.model.export_weights())

    def freeze_drafts(self):
        if self.model.mtp is not None:
            self.model.mtp.requires_grad_(False)
        if self.flash is not None:
            self.flash.eval().requires_grad_(False)

    def metadata(self):
        meta = self.model.export_metadata(self.tokenizer_sha256)
        meta.update(has_mtp=bool(self.flash is not None or self.model.mtp is not None),
                    posttrain=list(self.lineage))
        if self.flash is not None:
            current_sha = weights_digest(self.model.export_weights())
            target_sha = self.flash_target_sha256 or current_sha
            meta["koraflash"] = self.flash.metadata()
            meta["koraflash"].update(target_sha256=target_sha,
                                     current_base_sha256=current_sha,
                                     stale_vs_target=(target_sha != current_sha),
                                     tokenizer_sha256=self.tokenizer_sha256)
        return meta


def export_policy(directory, policy, *, step, record=None):
    """Keep the original production tensor layout. Store the head as a bound sidecar."""
    directory = Path(directory)
    meta = policy.metadata()
    if record is not None:
        meta["posttrain"].append(record)
    weights = policy.model.export_weights()
    meta.update(step=step, selection="raw", tensors={
        k: dict(shape=list(t.shape), dtype=str(t.dtype)) for k, t in weights.items()})
    payload = dict(meta=meta, weights=weights)
    if policy.flash is not None:
        payload["koraflash"] = policy.flash.state_dict()
        meta["koraflash"]["sha256"] = weights_digest(payload["koraflash"])
    path, sha = atomic_write(directory / "export.pt", lambda f: torch.save(payload, f))
    atomic_json(directory / "export.json", dict(meta, sha256=sha))
    return path


def read_snapshot(path):
    match = NAME.fullmatch(path.name)
    if not match or sha256_file(path) != match[3]:
        raise ValueError("Post-training checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["format"] != CHECKPOINT_FORMAT or state["step"] != int(match[1])
            or state["cycle"] != int(match[2]) or state["step"] != state["optimizer"]["step"]
            or state["step"] > state["cycle"] * state["contract"]["hyperparameters"].get("epochs", 1)
            or state["cursor"] < 0 or len(state["history"]) != state["cycle"]):
        raise ValueError("Inconsistent checkpoint position")
    return state


def load_policy(path, device="cpu", *, tokenizer_sha256=None, blackwell_triton=None,
                checkpoint_blocks=None, precision=None):
    path = Path(path)
    if path.is_dir():
        path = path / "export.pt"
    dev = torch.device(device)
    if precision is None:
        precision = "bf16" if dev.type == "cuda" else "fp32"
    if blackwell_triton is None:
        blackwell_triton = dev.type == "cuda"
    if checkpoint_blocks is None:
        checkpoint_blocks = False
    meta = None
    if path.name.startswith("step-"):
        state = verified_load(path)
        cfg, tok = state["contract"]["model"], state["contract"]["tokenizer_sha256"]
        weights = state["model"]
        source = path.stem.rsplit("-", 1)[-1]
    elif NAME.fullmatch(path.name):
        state = read_snapshot(path)
        cfg, tok = state["contract"]["config"], state["contract"]["tokenizer_sha256"]
        weights = state["model"]
        source = path.stem.rsplit("-", 1)[-1]
    else:
        side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        source = sha256_file(path)
        if side.pop("sha256") != source:
            raise ValueError("Production export checksum mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["meta"]
        if (digest(meta) != digest(side) or meta["format"] != "KORA2" or meta["version"] != 2
                or meta["architecture"] != "kora-v2.7plus-relu2"
                or meta["special_ids"] != dict(zip(SPECIAL, range(len(SPECIAL))))
                or meta["tied_output"] != "emb.weight"):
            raise ValueError("Incompatible KORA2 manifest")
        cfg, tok, weights = meta["config"], meta["tokenizer_sha256"], state["weights"]
    if tokenizer_sha256 is not None and tok != tokenizer_sha256:
        raise IncompatibleRun("Checkpoint and tokenizer SHA-256 differ")
    model = Kora510M(config_from(cfg, blackwell_triton=blackwell_triton,
                                 checkpoint_blocks=checkpoint_blocks))
    if meta is not None:
        expected = model.export_metadata(tok)
        for key in ("tap_ids", "route_anchor_ids", "tap_stage", "rms_eps", "rope", "experts",
                    "pointer", "semantic", "mhc2", "counts", "mtp", "block_order"):
            if digest(expected[key]) != digest(meta[key]):
                raise ValueError(f"Incompatible KORA2 field {key}")
    missing, extra = model.load_state_dict(weights, strict=False)
    if extra or any(meta is None or not key.endswith((".ema", ".ema1", ".ema2"))
                    for key in missing):
        raise ValueError(f"Unexpected target weights {missing}, {extra}")
    policy = Policy(model.to(device).eval(), tok, source,
                    lineage=tuple(meta.get("posttrain", ()) if meta else state.get("lineage", ())),
                    flash_target_sha256=None if meta is not None else state.get("flash_target_sha256"),
                    precision=precision)
    if state.get("koraflash") is not None:
        flash = policy.attach()
        flash.load_state_dict(state["koraflash"], strict=True)
        if meta is not None:
            spec = meta["koraflash"]
            current_sha = weights_digest(weights)
            bound_sha = spec["target_sha256"]
            stale = bool(spec.get("stale_vs_target", False))
            if (not meta.get("has_mtp") or spec["tokenizer_sha256"] != tok
                    or (bound_sha != current_sha) != stale
                    or spec.get("current_base_sha256", current_sha) != current_sha
                    or spec["sha256"] != weights_digest(state["koraflash"])
                    or any(digest(spec[k]) != digest(v) for k, v in flash.metadata().items())):
                raise ValueError("KoraFlash sidecar binding mismatch")
            policy.flash_target_sha256 = bound_sha
    elif meta is not None and ("koraflash" in meta or meta.get("has_mtp", model.c.enable_mtp) != model.c.enable_mtp):
        raise ValueError("Missing or inconsistent KoraFlash sidecar")
    policy.freeze_drafts()
    return policy


def cosine_factor(step, steps, warmup=0.03, floor=0.05, hold=0.0):
    if not 1 <= step <= steps:
        raise ValueError("Step outside the learning-rate schedule")
    warm = max(1, round(steps * warmup))
    if step <= warm:
        return step / warm
    start = max(warm, min(steps - 1, round(hold * steps)))
    u = max(0.0, (step - start) / max(1, steps - start))
    return floor + (1 - floor) * (1 + math.cos(math.pi * u)) / 2


class Update:
    """Bounded production head-wise NorMuon and AdamW with one finite-gradient gate."""

    def __init__(self, policy, steps, lr, weight_decay, *, draft_lr=None, max_norm=1.0):
        self.steps, self.max_norm, self.step = steps, max_norm, 0
        if (steps < 1 or not 0 < lr <= 1e-4 or not 0 <= weight_decay <= 0.1
                or not 0 < max_norm <= 5 or (draft_lr is not None and not 0 < draft_lr <= 1e-3)):
            raise ValueError("Invalid or unbounded optimizer settings")
        self.opts = {}
        self.params = []
        model = policy.model
        fast = model.c.blackwell_triton and policy.device.type == "cuda"
        trainable = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
        if trainable:
            groups = partition(model)
            for g in groups["muon"]:
                g.update(weight_decay=weight_decay, peak_lr=min(0.003, lr * min(40., g["mult"])))
            if groups["muon"]:
                self.opts["normuon"] = (ops.ConsolidatedNorMuon(groups["muon"], compile_kernels=True)
                                        if fast else ReferenceNorMuon(groups["muon"]))
            adam = []
            for group in groups["adamw"] + groups["sinkhorn"]:
                # Avoid pretraining multipliers on memory, confidence and routing controls.
                slow = group["group"] in ("control", "canon", "control_vec", "control_scalar",
                                          "values", "keys", "static_engram", "tied_vocab")
                adam.append(dict(params=group["params"], peak_lr=lr * (0.5 if slow else 1.),
                                 weight_decay=weight_decay if group["group"] == "matrix" else 0.))
            self.opts["adamw"] = torch.optim.AdamW(adam, betas=(0.9, 0.95), eps=1e-8,
                                                   fused=policy.device.type == "cuda")
        if draft_lr is not None:
            params = {name: p for name, p in policy.flash.named_parameters() if p.requires_grad}
            trainable.update({id(p): "flash." + n for n, p in params.items()})
            decay = [p for n, p in params.items() if p.ndim == 2 and n.endswith(".weight")]
            decay_ids = {id(p) for p in decay}
            other = [p for p in params.values() if id(p) not in decay_ids]
            self.opts["draft"] = torch.optim.AdamW(
                [dict(params=decay, peak_lr=draft_lr, weight_decay=weight_decay),
                 dict(params=other, peak_lr=draft_lr, weight_decay=0.)],
                betas=(0.9, 0.95), eps=1e-8, fused=policy.device.type == "cuda")
        self.params = [p for opt in self.opts.values() for g in opt.param_groups for p in g["params"]]
        self.layout = [trainable[id(p)] for p in self.params]
        if not self.params or len(set(self.layout)) != len(self.params) or len(self.params) != len(trainable):
            raise ValueError("Optimizer parameter coverage is not one-to-one")

    def zero(self):
        for opt in self.opts.values():
            opt.zero_grad(set_to_none=True)

    def commit(self, loss):
        if not math.isfinite(float(loss)):
            raise FloatingPointError("Nonfinite loss")
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.max_norm, error_if_nonfinite=True)
        if float(norm) == 0:
            raise FloatingPointError("Empty gradient update")
        for key, opt in self.opts.items():
            factor = (cosine_factor(self.step + 1, self.steps, .05, .1, .8)
                      if key == "draft" else cosine_factor(self.step + 1, self.steps))
            for group in opt.param_groups:
                group["lr"] = group["peak_lr"] * factor
            opt.step()
        self.step += 1
        return float(norm)

    def state_dict(self):
        return dict(step=self.step, layout=self.layout, parts={k: v.state_dict() for k, v in self.opts.items()})

    def load_state_dict(self, state):
        if state["layout"] != self.layout or set(state["parts"]) != set(self.opts):
            raise IncompatibleRun("Optimizer layout changed")
        for key, opt in self.opts.items():
            opt.load_state_dict(state["parts"][key])
        self.step = state["step"]


def train_args(stage, *, lr, steps):
    p = argparse.ArgumentParser(description=f"Kora 510M {stage}")
    p.add_argument("--init", type=Path, required=True, help="Pinned KORA2 export or checksummed checkpoint")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--holdout", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto",
                   help="Defaults to bf16 on cuda and fp32 on cpu")
    p.add_argument("--blackwell-triton", action=argparse.BooleanOptionalAction, default=None,
                   help="Enable Blackwell Triton kernels (defaults True on cuda, False on cpu)")
    p.add_argument("--checkpoint-blocks", action=argparse.BooleanOptionalAction, default=None,
                   help="Enable activation checkpointing on blocks (defaults True on cuda, False on cpu)")
    p.add_argument("--steps", type=int, default=steps)
    p.add_argument("--lr", type=float, default=lr)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.)
    p.add_argument("--seed", type=int, default=4829)
    p.add_argument("--save-every", type=int, default=128)
    p.add_argument("--resume", choices=("never", "auto", "required"), default="auto")
    p.add_argument("--max-seconds", type=float, help="Optional active time cap, including restored elapsed time")
    p.add_argument("--mini-fixtures", action="store_true", help="Allow tiny offline fixtures on the CPU mini only")
    p.set_defaults(stage=stage)
    return p


def check_args(args):
    if (args.steps < 1 or args.save_every < 1 or (args.max_seconds is not None
            and not 0 < args.max_seconds < math.inf)):
        raise ValueError("Invalid step count or time cap")
    if args.mini_fixtures and args.device != "cpu":
        raise ValueError("Fixtures are CPU-only")
    init = args.init if args.init.is_dir() else args.init.parent
    if init.resolve() == args.out.resolve():
        raise ValueError("Use a new output directory for each stage")
    precision, _, _ = resolve_runtime(args)
    seed_all(args.seed, args.device, precision=precision)


def hyperparameters(args):
    return {k: v for k, v in vars(args).items()
            if not isinstance(v, Path) and k not in ("resume", "max_seconds", "max_cycles", "save_every")}


def training_sources(stage):
    """Pin only the modules used by this stage. Store names and digests, never local paths."""
    common = ("posttrain_common", "dataset_manifest", "koraflash")
    per_stage = {
        "stage2": ("stage2_koraflash_mtp", "policy_math"),
        "stage3": ("stage3_sft",),
        "stage4": ("stage4_rlvr_drgrpo", "policy_math", "rollout", "verifier_sandbox", "_sandbox_worker"),
    }
    prod = ("config_510m", "model_510m", "checkpoint_510m", "optim_510m", "_optim_math",
            "blackwell_flash_copydoc_ce", "blackwell_triton_ops", "data_pack_510m", "eval_510m")
    return {f"{name}.py": sha256_file(base / f"{name}.py")
            for base, modules in ((ROOT, common + per_stage[stage]), (PROD, prod)) for name in modules}


def contract_for(policy, args, data):
    return dict(version=1, config=asdict(policy.model.c), tokenizer_sha256=policy.tokenizer_sha256,
                code_sha256=training_sources(args.stage),
                source_sha256=policy.source_sha256, hyperparameters=hyperparameters(args),
                data=data, torch=str(torch.__version__), threads=torch.get_num_threads(),
                flash=policy.flash.metadata() if policy.flash is not None else None)


class Run:
    """Only complete updates or complete skipped collections are resumable."""

    def __init__(self, args, policy, optimizer, data, *, started=None):
        self.args, self.policy, self.optimizer = args, policy, optimizer
        self.contract = contract_for(policy, args, data)
        self.directory = args.out / "checkpoints"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.started = started if started is not None else time.monotonic()
        self.restored_elapsed = 0.
        self.cursor = self.cycle = 0
        self.history = []
        self.rejected = set()
        self.limit = args.max_seconds or math.inf
        if args.device == "cuda":
            self.limit = min(self.limit, BUDGETS[args.stage] * 3600 / CU_PER_HOUR - 120.)
        self.restore()

    @property
    def step(self):
        return self.optimizer.step

    def elapsed(self):
        return self.restored_elapsed + time.monotonic() - self.started

    def remaining(self):
        return self.step < self.args.steps and self.elapsed() < self.limit

    def candidates(self):
        paths = list(self.directory.glob("update-*.pt"))
        return sorted(paths, key=lambda p: p.name, reverse=True)

    def restore(self):
        paths = self.candidates()
        if self.args.resume == "never" and (paths or (self.args.out / "export.pt").exists()):
            raise FileExistsError("Output directory already contains a run")
        if not paths:
            if self.args.resume == "required" or (self.args.out / "export.pt").exists():
                raise RuntimeError("No matching checkpoint. Refusing to restart.")
            return
        for path in paths:
            try:
                state = read_snapshot(path)
                if state["contract"] != self.contract:
                    raise IncompatibleRun("Checkpoint source, implementation, data, architecture or schedule changed")
                self.policy.model.load_state_dict(state["model"])
                if self.policy.flash is not None:
                    self.policy.flash.load_state_dict(state["koraflash"])
                    self.policy.flash_target_sha256 = state.get("flash_target_sha256",
                                                                self.policy.flash_target_sha256)
                self.optimizer.load_state_dict(state["optimizer"])
                restore_rng(state["rng"], self.policy.device)
                self.cursor, self.cycle = state["cursor"], state["cycle"]
                self.history = state["history"]
                self.restored_elapsed = state["elapsed"]
                return
            except IncompatibleRun:
                raise
            except (ValueError, KeyError, TypeError, OSError, EOFError, RuntimeError, pickle.UnpicklingError) as exc:
                if isinstance(exc, torch.OutOfMemoryError):
                    raise
                self.rejected.add(path.name)
                warnings.warn(f"Rejected {path.name} ({type(exc).__name__})", stacklevel=2)
        raise RuntimeError("Every checkpoint failed verification")

    def save(self):
        state = dict(format=CHECKPOINT_FORMAT, contract=self.contract, cursor=self.cursor,
                     cycle=self.cycle, step=self.step, elapsed=self.elapsed(), history=self.history,
                     model=self.policy.model.state_dict(), optimizer=self.optimizer.state_dict(),
                     koraflash=None if self.policy.flash is None else self.policy.flash.state_dict(),
                     flash_target_sha256=self.policy.flash_target_sha256,
                     rng=capture_rng(self.policy.device), lineage=(*self.policy.lineage, self.contract))
        path = self.directory / f"update-{self.step:010d}-cycle-{self.cycle:010d}.pt"
        final, _ = atomic_write(path, lambda f: torch.save(state, f), name_with_hash=True)
        good = [p for p in self.candidates() if p.name not in self.rejected and p != final]
        for old in good[2:]:
            old.unlink(missing_ok=True)
        return final

    def record(self, metrics, consumed):
        self.cycle += 1
        self.cursor += consumed
        item = dict(step=self.step, cycle=self.cycle, **metrics)
        print(json.dumps(item, allow_nan=False, sort_keys=True), flush=True)
        self.history.append(item)
        if self.cycle % self.args.save_every == 0 and self.step < self.args.steps:
            self.save()

    def finish(self, validation=None):
        self.save()
        complete = self.step == self.args.steps
        result = dict(complete=complete, step=self.step, cycle=self.cycle, cursor=self.cursor,
                      contract=self.contract, history=self.history, validation=validation,
                      planning_cu=BUDGETS[self.args.stage], elapsed_seconds=self.elapsed(),
                      limits=dict(max_seconds=self.args.max_seconds, max_cycles=getattr(self.args, "max_cycles", None),
                                  save_every=self.args.save_every))
        if complete:
            export_policy(self.args.out, self.policy, step=self.step, record=self.contract)
        atomic_json(self.args.out / "metrics.json", result)
        return result
