"""Deterministic, bounded-window FFD packing of pretokenized Kora documents.

Shards are raw little-endian uint16 streams of [BOS, ..., EOS] documents.
Bit 15 marks a masked target. Each adjacent within-document pair appears once.
A segment is (shard index, input offset, exclusive input end). It is enough
to fetch the labels too, including the last label across a window boundary.
"""

from __future__ import annotations

import hashlib
import random
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np
import torch

from config_510m import BOS, EOS, IGNORE

MASK = 1 << 15
TOKEN = MASK - 1
Segment = tuple[int, int, int]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Shards:
    """Map a bounded set of immutable files. Hash each on first access per process."""

    def __init__(self, path, vocab=32768, *, max_open=8):
        root = Path(path)
        self.files = sorted(root.glob("*.bin")) if root.is_dir() else [root]
        if not self.files:
            raise ValueError(f"No .bin shards in {root}")
        self.vocab = vocab
        self.manifest = [(p.name, p.stat().st_size) for p in self.files]
        if not 2 <= vocab <= MASK or any(n < 4 or n % 2 for _, n in self.manifest):
            raise ValueError("Invalid vocabulary or uint16 shard size")
        self.hashes = {}
        self.open_files = OrderedDict()
        self.max_open = max_open

    def get(self, index):
        if not 0 <= index < len(self.files):
            raise ValueError("Invalid shard index")
        if index not in self.open_files:
            path = self.files[index]
            raw = np.memmap(path, mode="r", dtype="<u2")
            if raw.nbytes != self.manifest[index][1]:
                raise ValueError("Shard size changed during training")
            # Produce offsets in bounded scratch space even for multi-GB shards.
            offsets = []
            digest = hashlib.sha256()
            for start in range(0, len(raw), 1 << 21):
                chunk = raw[start:start+(1 << 21)]
                digest.update(chunk)
                ids = chunk & TOKEN
                if ids.max() >= self.vocab:
                    raise ValueError(f"Out-of-vocabulary token in {path.name}")
                offsets.append(np.flatnonzero(ids == BOS) + start)
            begins = np.concatenate(offsets)
            ends = np.append(begins[1:], len(raw)) - 1
            if (not len(begins) or begins[0] != 0 or np.any(ends <= begins)
                    or not np.all((raw[ends] & TOKEN) == EOS)):
                raise ValueError(f"Require BOS ... EOS framing in {path.name}")
            stamp = digest.hexdigest()
            if self.hashes.setdefault(index, stamp) != stamp:
                raise ValueError(f"Shard digest changed for {path.name}")
            self.open_files[index] = (raw, np.append(begins, len(raw)))
            if len(self.open_files) > self.max_open:
                self.open_files.popitem(last=False)
        self.open_files.move_to_end(index)
        return self.open_files[index]

    def close(self):
        """Release file mappings after the last borrowed document view is discarded."""
        self.open_files.clear()

    def documents(self):
        for index in range(len(self.files)):
            raw, offsets = self.get(index)
            for i in range(len(offsets)-1):
                yield raw[offsets[i]:offsets[i+1]]


def first_fit_decreasing(segments, context, prefix=()):
    """O(N log N) first fit via the leftmost max-capacity segment tree.

    A long document reserves whole rows plus one final bin. Its tail can
    share that last row only with BOS-prefixed documents. Long documents
    stay contiguous. Return bins in opening order with their unused capacity.
    """
    if context <= 0 or any(end <= start for _, start, end in segments):
        raise ValueError("Invalid FFD input")
    width = 1 << max(0, (len(segments)+int(bool(prefix))-1).bit_length())
    tree = [0] * (2*width)
    bins = []
    if prefix:
        bins.append(list(prefix))
        i = width
        tree[i] = -sum(hi-lo for _, lo, hi in prefix) % context
        while i > 1:
            i //= 2
            tree[i] = tree[2*i]
    for segment in sorted(segments, key=lambda ref: ref[1]-ref[2]):
        length = segment[2]-segment[1]
        if tree[1] >= length:
            i = 1
            while i < width:
                i = 2*i if tree[2*i] >= length else 2*i+1
            bins[i-width].append(segment)
            tree[i] -= length
        else:
            i = width+len(bins)
            bins.append([segment])
            tree[i] = -length % context
        while i > 1:
            i //= 2
            tree[i] = max(tree[2*i], tree[2*i+1])
    return [(items, tree[width+i]) for i, items in enumerate(bins)]


class PackedStream:
    """No implicit wrapping. Persist both the lookahead cursor and all pending spans."""

    VERSION = 2

    def __init__(self, shards, *, vocab=32768, seed=4829, window_docs=8192, repeat=False):
        self.source = shards if isinstance(shards, Shards) else Shards(shards, vocab)
        if window_docs < 1:
            raise ValueError("window_docs must be positive")
        self.rng = random.Random(seed)
        self.window_docs, self.repeat = window_docs, repeat
        self.shard_idx = self.doc_offset = self.epoch = self.token_count = 0
        self.pending = deque()
        self.available = 0
        self.read_count = 0
        self.last_context = None
        self.spill_rows = 0

    def _read_window(self):
        segments = []
        while len(segments) < self.window_docs:
            if self.shard_idx == len(self.source.files):
                # Never mix two epochs within a planning window.
                if segments or not self.repeat:
                    break
                self.shard_idx = self.doc_offset = 0
                self.epoch += 1
            _, offsets = self.source.get(self.shard_idx)
            end = min(len(offsets)-1, self.doc_offset+self.window_docs-len(segments))
            for j in range(self.doc_offset, end):
                segments.append((self.shard_idx, int(offsets[j]), int(offsets[j+1])-1))
            self.doc_offset = end
            if end == len(offsets)-1:
                self.shard_idx += 1
                self.doc_offset = 0
        return segments

    def _refill(self, context):
        segments = self._read_window()
        if not segments:
            raise StopIteration("Insufficient unconsumed document pairs for another complete row")
        self.rng.shuffle(segments)
        self._plan(segments, context, self.pending)
        added = sum(end-start for _, start, end in segments)
        self.available += added
        self.read_count += added

    def _plan(self, segments, context, prefix):
        bins = first_fit_decreasing(segments, context, prefix)
        # Reserve a leading bin for a possible mid-document carry. It must
        # stay first, including across another immediate context transition.
        first, free = bins.pop(0) if prefix else ([], 0)
        full = [rows for rows, slack in bins if not slack]
        partial = [rows for rows, slack in bins if slack]
        self.rng.shuffle(full)
        self.rng.shuffle(partial)
        self.pending = deque(first)
        # If no whole document fits the carry, spill from the partial bins first.
        for groups in ((partial, full) if free else (full, partial)):
            self.pending.extend(segment for group in groups for segment in group)

    def _rebucket(self, context):
        # A context change may leave one partial document at the front. Re-bin
        # only whole remaining documents. The partial prefix stays at row zero.
        if self.last_context not in (None, context) and self.pending:
            front = self.pending.popleft()
            idx, start, _ = front
            raw, _ = self.source.get(idx)
            if int(raw[start] & TOKEN) == BOS:
                self.pending.appendleft(front)
                front = None
            self._plan(list(self.pending), context, [front] if front else [])
        self.last_context = context

    def _take(self, batch, context):
        self._rebucket(context)
        packed = np.empty((2, batch, context), dtype=np.int64)
        for row in range(batch):
            while self.available < context:
                self._refill(context)
            col = 0
            while col < context:
                index, start, end = self.pending.popleft()
                raw, _ = self.source.get(index)
                take = min(end-start, context-col)
                if col and int(raw[start] & TOKEN) != BOS:
                    raise RuntimeError("An unmarked document continuation entered a row")
                packed[0, row, col:col+take] = raw[start:start+take]
                packed[1, row, col:col+take] = raw[start+1:start+take+1]
                if start+take < end:
                    if col:
                        self.spill_rows += 1
                    self.pending.appendleft((index, start+take, end))
                col += take
                self.available -= take
        self.token_count += batch*context
        if self.token_count + self.available != self.read_count:
            raise RuntimeError("Broken data accounting")
        packed[0] &= TOKEN
        y = packed[1]
        y[(y >= MASK) | (y == BOS)] = IGNORE
        return tuple(torch.from_numpy(t) for t in packed)

    def next_batch(self, batch, context):
        if batch < 1 or context < 2:
            raise ValueError("Invalid batch dimensions")
        # A failed last batch cannot consume an uncheckpointed partial update.
        before = self.state_dict()
        try:
            return self._take(batch, context)
        except Exception:
            self.load_state_dict(before)
            raise

    def state_dict(self):
        return dict(version=self.VERSION, manifest=self.source.manifest, vocab=self.source.vocab,
                    hashes=dict(self.source.hashes), window_docs=self.window_docs, repeat=self.repeat,
                    shard_idx=self.shard_idx, doc_offset=self.doc_offset, token_count=self.token_count,
                    read_count=self.read_count, epoch=self.epoch, rng_state=self.rng.getstate(),
                    pending=list(self.pending), last_context=self.last_context, spill_rows=self.spill_rows)

    def load_state_dict(self, state):
        if (state["version"] != self.VERSION or state["manifest"] != self.source.manifest
                or state["vocab"] != self.source.vocab or state["window_docs"] != self.window_docs
                or state["repeat"] != self.repeat):
            raise ValueError("Data contract mismatch")
        idx, off = state["shard_idx"], state["doc_offset"]
        if not 0 <= idx <= len(self.source.files) or off < 0:
            raise ValueError("Invalid stream cursor")
        for i, digest in state["hashes"].items():
            if not 0 <= i < len(self.source.files) or self.source.hashes.get(i, digest) != digest:
                raise ValueError("Different shard content at resume")
        if self.source.hashes.keys() - state["hashes"].keys():
            self.source.close()
        self.source.hashes = dict(state["hashes"])
        if idx == len(self.source.files):
            if off:
                raise ValueError("Bad end-of-stream offset")
        elif off and off >= len(self.source.get(idx)[1])-1:
            raise ValueError("Document offset outside shard")
        available = 0
        for index in dict.fromkeys(span[0] for span in state["pending"]):
            if index not in state["hashes"]:
                raise ValueError("Missing digest for a prefetched shard")
            # Verify unread lookahead even when the cursor is already in a later shard.
            self.source.get(index)
        for index, start, end in state["pending"]:
            if index not in state["hashes"] or not 0 <= start < end < self.source.manifest[index][1]//2:
                raise ValueError("Invalid prefetched span")
            available += end-start
        if state["token_count"] < 0 or state["read_count"] != available + state["token_count"]:
            raise ValueError("Cursor position and prefetched spans disagree")
        self.rng.setstate(state["rng_state"])
        self.pending = deque(state["pending"])
        self.available = available
        for key in ("shard_idx", "doc_offset", "token_count", "read_count", "epoch",
                    "last_context", "spill_rows"):
            setattr(self, key, state[key])

