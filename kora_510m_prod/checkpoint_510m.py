"""Atomic, checksummed single-writer snapshots. Recovery never starts over silently."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import pickle
import random
import re
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch

from config_510m import MILESTONES
from data_pack_510m import sha256_file

_PATTERN = re.compile(r"step-(\d+)-tok-(\d+)-(rolling|[A-Za-z0-9_]+)-([0-9a-f]{64})\.pt")


class IncompatibleRun(ValueError):
    """Stop instead of falling back to a different experiment or corpus."""


def _fsync_directory(directory):
    if os.name == "nt":
        return
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        # Some mounted filesystems do not implement directory sync.
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EBADF):
            raise


class _HashingWriter:
    def __init__(self, stream):
        self.stream, self.sha = stream, hashlib.sha256()

    def write(self, data):
        written = self.stream.write(data)
        if written != len(data):
            raise OSError("Short write while saving checkpoint")
        self.sha.update(data)
        return written

    def flush(self):
        self.stream.flush()


def atomic_write(path, write, *, name_with_hash=False):
    """Publish a complete file in one rename. The temporary file is on the same mount."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="."+path.stem+"-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            sink = _HashingWriter(stream)
            write(sink)
            sink.flush()
            os.fsync(stream.fileno())
        digest = sink.sha.hexdigest()
        if name_with_hash:
            path = path.with_name(f"{path.stem}-{digest}{path.suffix}")
        os.replace(tmp, path)
        _fsync_directory(path.parent)
        return path, digest
    finally:
        Path(tmp).unlink(missing_ok=True)


def atomic_json(path, obj):
    data = (json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=True)+"\n").encode()
    return atomic_write(path, lambda f: f.write(data))[0]


def capture_rng(device):
    np_state = np.random.get_state()
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                numpy=(np_state[0], np_state[1].tolist(), *np_state[2:]),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_rng(state, device):
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((np_state[0], np.asarray(np_state[1], dtype=np.uint32), *np_state[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda":
        if state["cuda"] is None:
            raise IncompatibleRun("Missing CUDA RNG state")
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def marker(tokens, batch_tokens, milestone_tokens=MILESTONES, boundary=None):
    labels = [f"m{m}" for m in milestone_tokens if tokens-batch_tokens < m <= tokens]
    if boundary:
        labels.append(boundary)
    return "_".join(labels) if labels else "rolling"


def verified_load(path):
    path = Path(path)
    match = _PATTERN.fullmatch(path.name)
    if not match or sha256_file(path) != match[4]:
        raise ValueError(f"Bad checkpoint name or SHA-256 for {path.name}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != "kora-510m-resume-v1":
        raise ValueError("Invalid checkpoint format")
    step, tokens = int(match[1]), int(match[2])
    if (step != state["step"] or tokens != state["tokens"] or step != state["optimizer"]["completed"]
            or tokens != state["data"]["token_count"]
            or tokens != step*state["optimizer"]["schedule"]["batch_tokens"]):
        raise ValueError("Step, data and optimizer positions disagree")
    return state


class Checkpoints:
    def __init__(self, directory, keep=3, *, milestones=MILESTONES):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if keep < 1:
            raise ValueError("At least one rolling checkpoint is required")
        self.keep = keep
        self.milestones = milestones
        self.rejected = []

    def candidates(self):
        def order(path):
            m = _PATTERN.fullmatch(path.name)
            return int(m[1]), m[3] != "rolling", path.name
        return sorted((p for p in self.directory.glob("step-*.pt") if _PATTERN.fullmatch(p.name)),
                      key=order, reverse=True)

    def save(self, model, opt, stream, contract, *, elapsed=0., boundary=None):
        step, tokens = opt.completed, stream.token_count
        batch = opt.schedule.batch_tokens
        if tokens != step*batch:
            raise ValueError("Refusing to checkpoint a partially consumed optimizer update")
        tag = marker(tokens, batch, self.milestones, boundary)
        path = self.directory / f"step-{step:012d}-tok-{tokens:015d}-{tag}.pt"
        payload = dict(format="kora-510m-resume-v1", step=step, tokens=tokens, contract=contract,
                       elapsed=float(elapsed), model=model.state_dict(), optimizer=opt.state_dict(),
                       rng=capture_rng(opt.device), data=stream.state_dict())
        saved, _ = atomic_write(path, lambda f: torch.save(payload, f), name_with_hash=True)
        # A corrupt generation rejected at restore never displaces a good fallback.
        rolling = [p for p in self.candidates() if _PATTERN.fullmatch(p.name)[3] == "rolling"
                   and p.name not in self.rejected]
        for old in rolling[self.keep:]:
            old.unlink(missing_ok=True)
        return saved

    def restore(self, model, opt, stream, contract, resume="auto"):
        paths = self.candidates()
        if resume == "never":
            if paths:
                raise FileExistsError("Run directory already contains checkpoints")
            return None
        if resume != "auto":
            paths = [Path(resume)]
        if not paths:
            if any(self.directory.glob("step-*.pt")):
                raise RuntimeError("Checkpoint files found but none have valid names")
            return None
        for path in paths:
            try:
                state = verified_load(path)
                if state["contract"] != contract:
                    raise IncompatibleRun("Run contract changed. Use the same model, corpus and schedule.")
                stream.load_state_dict(state["data"])
                model.load_state_dict(state["model"], strict=True)
                opt.load_state_dict(state["optimizer"])
                restore_rng(state["rng"], opt.device)
                return dict(step=state["step"], tokens=state["tokens"],
                            elapsed=state["elapsed"], file=path.name)
            except IncompatibleRun:
                raise
            except (OSError, EOFError, pickle.UnpicklingError, ValueError, RuntimeError, TypeError, KeyError, IndexError,
                    AttributeError, OverflowError) as exc:
                if isinstance(exc, (torch.OutOfMemoryError, MemoryError)):
                    raise
                self.rejected.append(path.name)
                warnings.warn(f"Rejected {path.name} ({type(exc).__name__}) {exc}", stacklevel=2)
        raise RuntimeError("No valid checkpoint. Refusing to restart at token zero.")


def export_model(directory, model, tokenizer_sha256, step, choice):
    """FP32 master tensors plus explicit KORA2 conversion metadata, without training state."""
    directory = Path(directory)
    meta = model.export_metadata(tokenizer_sha256)
    meta.update(step=step, selection=choice)
    weights = model.export_weights()
    meta["tensors"] = {n: dict(shape=list(t.shape), dtype=str(t.dtype)) for n, t in weights.items()}
    path, digest = atomic_write(directory/"export.pt",
                                lambda f: torch.save(dict(meta=meta, weights=weights), f))
    atomic_json(directory/"export.json", dict(meta, sha256=digest))
    return path

