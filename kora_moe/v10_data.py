"""Read a verified immutable frontier generation. There is no network fallback."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from v10_core import BOS, C, V

SEED = 4829
DRAWS = 5000
MIB = 1024**2
BENCH_COUNTS = dict(arc=2376, hella=10042, piqa=1838, lambada=5153, human=164, mbpp=500)
MIX = {"en": 45, "cosmo": 30, "code": 25}
START = time.monotonic()
LOG_PATH = None


def log(*args):
    line = " ".join((f"[{time.monotonic() - START:7.1f}s]", *map(str, args)))
    print(line, flush=True)
    if LOG_PATH is not None:
        with LOG_PATH.open("a", encoding="utf8") as f:
            f.write(line + "\n")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def cloud(work=None):
    if os.name != "posix" or Path.cwd() != Path("/content"):
        raise RuntimeError("Only /content on the GPU runtime may hold corpora")
    if work is not None and (
        work.is_symlink()
        or work.resolve().parent != Path("/content")
        or not work.name.startswith("v10_")
    ):
        raise ValueError("data directory must be /content/v10_<id>")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("requires a BF16 CUDA runtime")


def byte_goals(mib):
    """Largest remainder apportionment preserves the exact requested byte total."""
    size = mib * MIB
    goals = {key: size * w // 100 for key, w in MIX.items()}
    order = sorted(MIX, key=lambda key: size * MIX[key] % 100, reverse=True)
    for key in order[: size - sum(goals.values())]:
        goals[key] += 1
    return goals


def byte_table(tok):
    plain = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    inv = {chr(i): i for i in plain}
    inv.update({chr(256 + j): b for j, b in enumerate(i for i in range(256) if i not in plain)})
    return [bytes(inv[c] for c in tok.id_to_token(i)) for i in range(V)]


def rare_set(train_ids):
    freq = np.zeros(V, np.int64)
    for docs in train_ids.values():
        for j in range(0, len(docs), 512):
            freq += np.bincount(np.concatenate(docs[j : j + 512]), minlength=V)
    # Stable cutoff: the most frequent 20% get priority at the lower ID on ties.
    order = np.argsort(-freq, kind="stable")
    rare = np.ones(V, dtype=bool)
    rare[order[: round(0.2 * V)]] = False
    return rare, freq


def repeats(ids, rare):
    # A previous occurrence anywhere in the document counts, even beyond the current context.
    _, first = np.unique(ids, return_index=True)
    is_repeat = rare[ids].copy()
    is_repeat[first] = False
    return is_repeat


CONTENT = Path("/content")
CACHE_ROOT = CONTENT / "shared_cache_v7"
DEFAULT_REUSE = "/content/shared_cache_v7"
CACHE_SCHEMA = "bytejepa-frontier-1"
CACHE_PATH = re.compile(
    r"/content/(?:shared_512m|shared_cache_v5[cd]|shared_cache_v[67]|(?:trimem|frontier|polish|v6|v7)_[A-Za-z0-9_-]+)"
)
STREAMS = {"train": tuple(MIX), "val": (*MIX, "wiki")}
CACHE_FILES = {"tokenizer.json", "benchmarks.json.gz"} | {
    f"{split}_{key}.{suffix}"
    for split, keys in STREAMS.items()
    for key in keys
    for suffix in ("u16", "u64")
}
IDENTITY = (
    "mib",
    "mix",
    "document_hashes",
    "tokenizer_sha",
    "counts_sha",
    "train_tokens",
    "train_bytes",
    "benchmarks",
    "group_overlap",
)


def reuse_path(value):
    if not CACHE_PATH.fullmatch(value):
        raise ValueError("reuse path must name an allowed directory directly under /content")
    return value


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_identity(meta, mib, anchor=None):
    if (
        meta.get("mib") != mib
        or meta.get("mix") != MIX
        or meta.get("group_overlap") != 0
        or meta.get("benchmarks") != BENCH_COUNTS
        or meta.get("train_bytes") != mib * MIB
    ):
        raise ValueError("incompatible cache protocol or byte count")
    if mib in (256, 512) and any(
        meta["filters"][k]["train_bytes"] != goal for k, goal in byte_goals(mib).items()
    ):
        raise ValueError("cached domain byte budget mismatch")
    if any(key not in meta for key in IDENTITY):
        raise ValueError("incomplete cache identity")
    if anchor is not None:
        for key in IDENTITY:
            if key not in anchor or anchor[key] != meta[key]:
                raise ValueError("source manifest mismatch: " + key)
    for split, keys in STREAMS.items():
        if set(meta["document_hashes"][split]) != set(keys):
            raise ValueError("unexpected corpus domains")
        if any(not re.fullmatch(r"[0-9a-f]{64}", meta["document_hashes"][split][k]) for k in keys):
            raise ValueError("invalid corpus hash")
    if (
        not isinstance(meta["train_tokens"], int)
        or not 0 < meta["train_tokens"] <= meta["train_bytes"]
        or any(not re.fullmatch(r"[0-9a-f]{64}", meta[k]) for k in ("counts_sha", "tokenizer_sha"))
    ):
        raise ValueError("invalid cache identity")


def generation_paths(root, mib):
    if root.is_symlink():
        raise ValueError("refusing a redirected cache directory")
    pointer = root / f"current_{mib}.json"
    if pointer.exists():
        if pointer.is_symlink() or pointer.stat().st_size > 1024:
            raise ValueError("invalid cache pointer")
        digest = json.loads(pointer.read_text(encoding="utf8"))["sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid cache digest")
        return root / ("v1_" + digest), digest
    if (root / "index.json").exists():
        sidecar = root / "index.sha256"
        if not sidecar.is_file() or sidecar.is_symlink() or sidecar.stat().st_size > 128:
            raise ValueError("cache lacks a digest")
        return root, sidecar.read_text(encoding="ascii").strip()
    return None


def check_generation(directory, digest, mib, anchor=None):
    index_path = directory / "index.json"
    if (
        directory.is_symlink()
        or index_path.is_symlink()
        or not index_path.is_file()
        or index_path.stat().st_size > MIB
        or file_sha(index_path) != digest
    ):
        raise ValueError("cache index SHA-256 mismatch")
    index = json.loads(index_path.read_text(encoding="utf8"))
    if (
        index["schema"] != CACHE_SCHEMA
        or index["vocab"] != V
        or index["context"] != C
        or set(index["files"]) != CACHE_FILES
    ):
        raise ValueError("unrecognized cache schema")
    meta = index["meta"]
    validate_identity(meta, mib, anchor)
    for name, entry in index["files"].items():
        path = directory / name
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != entry["size"]
            or not 0 < entry["size"] <= 2 * 512 * MIB
            or file_sha(path) != entry["sha256"]
        ):
            raise ValueError("cache payload SHA-256 mismatch: " + name)
    if index["files"]["tokenizer.json"]["sha256"] != meta["tokenizer_sha"]:
        raise ValueError("tokenizer fingerprint mismatch")
    return meta


def read_generation(directory, digest, mib, anchor=None):
    from tokenizers import Tokenizer

    meta = check_generation(directory, digest, mib, anchor)
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    if tok.get_vocab_size() != V or len(tok.encode("0123456789").ids) != 10:
        raise ValueError("invalid BPE vocabulary")
    with gzip.open(directory / "benchmarks.json.gz", "rb") as f:
        raw = f.read(128 * MIB + 1)
        if len(raw) > 128 * MIB:
            raise ValueError("unexpected benchmark size")
        bench = json.loads(raw)
    if {k: len(v) for k, v in bench.items()} != BENCH_COUNTS:
        raise ValueError("benchmark inventory mismatch")
    lengths = np.array(list(map(len, byte_table(tok))), dtype=np.int64)
    streams = {}
    freq = np.zeros(V, np.int64)
    for split, keys in STREAMS.items():
        streams[split] = {}
        for key in keys:
            indices = directory / f"{split}_{key}.u16"
            boundaries = directory / f"{split}_{key}.u64"
            if indices.stat().st_size % 2 or boundaries.stat().st_size % 8:
                raise ValueError("misaligned token array")
            flat = np.fromfile(indices, dtype="<u2")
            flat.setflags(write=False)
            offsets = np.fromfile(boundaries, dtype="<u8")
            if (
                len(offsets) < 2
                or offsets[0] != 0
                or offsets[-1] != len(flat)
                or not (offsets[1:] > offsets[:-1]).all()
                or int(flat.max()) >= V
            ):
                raise ValueError("bad document boundaries or token IDs")
            if key in MIX:
                stat = meta["filters"][key]
                counts = np.zeros(V, np.int64)
                for lo in range(0, len(flat), 2**21):
                    counts += np.bincount(flat[lo : lo + 2**21], minlength=V)
                if split == "train":
                    freq += counts
                if (
                    len(offsets) - 1 != stat[split + "_docs"]
                    or int(counts @ lengths) != stat[split + "_bytes"]
                ):
                    raise ValueError("cached stream statistics mismatch")
            streams[split][key] = [flat[int(i) : int(j)] for i, j in pairwise(offsets)]
    if sha(freq.tobytes()) != meta["counts_sha"] or int(freq.sum()) != meta["train_tokens"]:
        raise ValueError("training frequency mismatch")
    return tok, streams["train"], streams["val"], bench, meta


def resolve_reuse(source, mib, canonical):
    """Resolve one immutable cache. A manifest alone is a reference, not a token array."""
    if source is None:
        return None, None
    if source.is_symlink():
        raise ValueError("redirected source directory")
    anchor_file = source / "manifest.json"
    anchor = None
    if anchor_file.exists():
        if anchor_file.is_symlink() or anchor_file.stat().st_size > 4 * MIB:
            raise ValueError("invalid source manifest")
        anchor = json.loads(anchor_file.read_text(encoding="utf8"))
        validate_identity(anchor, mib)
    cache = generation_paths(source, mib)
    if cache is None and source != canonical and anchor is not None:
        digest = anchor.get("cache_sha256")
        if digest is not None:
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("invalid generation digest")
            if (canonical / ("v1_" + digest)).exists():
                cache = canonical / ("v1_" + digest), digest
        else:
            # Step 5B's default output has only a manifest. A matching 5C cache
            # on the same VM may already have been published by a previous run.
            cache = generation_paths(canonical, mib)
            if cache is not None:
                # An unrelated, intact cache is not evidence that this source is corrupt.
                # Discard a canonical pointer that belongs to another corpus.
                directory, digest = cache
                index = directory / "index.json"
                if (
                    directory.is_symlink()
                    or index.is_symlink()
                    or not index.is_file()
                    or index.stat().st_size > MIB
                    or file_sha(index) != digest
                ):
                    raise ValueError("cache index SHA-256 mismatch")
                other = json.loads(index.read_text(encoding="utf8"))["meta"]
                if any(other.get(key) != anchor.get(key) for key in IDENTITY):
                    cache = None
    return cache, anchor


def load_verified(source, mib, canonical):
    """Read in place. Never replace a missing requested generation with a different corpus."""
    if canonical.is_symlink():
        raise ValueError("redirected canonical cache")
    cache, anchor = resolve_reuse(source, mib, canonical)
    if cache is None:
        raise FileNotFoundError(
            f"No verified {mib} MiB generation at {source}. No download attempted."
        )
    directory, digest = cache
    log("Checking SHA-256 and document boundaries", directory)
    tok, train_ids, val_ids, bench, meta = read_generation(directory, digest, mib, anchor)
    return (
        tok,
        train_ids,
        val_ids,
        bench,
        dict(
            meta,
            cache_sha256=digest,
            cache_status="verified_cache",
            cache_schema=CACHE_SCHEMA,
            cache_root=str(directory.parent),
            cache_directory=str(directory),
            reuse_data_from=str(source),
        ),
    )


def obtain_data(work, mib, reuse=DEFAULT_REUSE):
    cloud(work)
    return load_verified(Path(reuse_path(reuse)), mib, CACHE_ROOT)


class PackedSchedule:
    """Assign whole documents to lanes. Each target occurs once in chronological order.

    x = [BOS, doc[:-1]], y = doc. No target is a BOS, even across a window
    boundary. Rows at the next step continue the same lane. Append-only padding.
    """

    def __init__(self, streams, batch, context=C, seed=SEED):
        import heapq

        if min(batch, context) < 1:
            raise ValueError("invalid batch or context")
        docs = [doc for stream in streams.values() for doc in stream]
        random.Random(seed).shuffle(docs)
        lanes = [[] for _ in range(batch)]
        queue = [(0, lane) for lane in range(batch)]
        for doc in docs:
            if len(doc) == 0:
                raise ValueError("empty document")
            length, lane = heapq.heappop(queue)
            lanes[lane].append(doc)
            heapq.heappush(queue, (length + len(doc), lane))
        self.tokens = sum(length for length, _ in queue)
        self.steps = (max(queue)[0] + context - 1) // context
        if self.steps < 1:
            raise ValueError("empty corpus")
        x = np.full((batch, self.steps * context), BOS, dtype=np.uint16)
        y = np.full_like(x, V)
        for i, lane in enumerate(lanes):
            pos = 0
            for doc in lane:
                end = pos + len(doc)
                x[i, pos + 1 : end] = doc[:-1]
                y[i, pos:end] = doc
                pos = end
        self.x, self.y = (a.reshape(batch, self.steps, context).transpose(1, 0, 2) for a in (x, y))
        digest = hashlib.sha256(str((batch, context, seed, self.steps)).encode())
        for a in (x, y):
            digest.update(memoryview(a))
        self.sha256 = digest.hexdigest()
        self.valid = np.count_nonzero(self.y != V, axis=(1, 2))
        if self.valid.sum() != self.tokens or not self.valid.all():
            raise ValueError("schedule token count mismatch")

    def get(self, step, device):
        x = torch.from_numpy(self.x[step].astype(np.int64)).to(device)
        y = torch.from_numpy(self.y[step].astype(np.int64)).to(device)
        return x, y.masked_fill_(y == V, -100)
