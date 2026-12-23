"""Batched cached Kora sampling and a memory-backed native rollout bridge."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
import sys
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from rlvr_paths import RS
import torch
from torch.nn import functional as F
import export_kora_bin as binary
import kora_model as km
from kora_chat import STOPS

MASK64 = (1 << 64) - 1


def mix64(z):
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def row_seed(seed, index):
    return (seed + mix64(index << 10)) & MASK64


def sample_seed(seed, sample):
    return (seed + mix64(sample)) & MASK64


def uniform(seed, position):
    return (mix64(seed + 0x9E3779B97F4A7C15 * (position + 1)) >> 11) / (1 << 53)


class ImageWriter:
    """Reuse the KORA1 layout, cast into one slab and transfer it once per refresh."""

    def __init__(self, model, tokenizer):
        self.model = model
        tok = Path(tokenizer).read_bytes()
        digest = hashlib.sha256(tok).hexdigest()
        if model.export_meta.get("tokenizer_sha256") != digest:
            raise ValueError("tokenizer checksum mismatch")
        if sys.byteorder != "little":
            raise ValueError("KORA1 needs a little-endian host")
        state = model.state_dict()
        if getattr(model, "frequency", None) is not None:
            state["frequency"] = model.frequency
        offset, records = 0, {}
        for name, value in sorted(state.items()):
            kind = binary.storage(name, value, "bf16")
            size = value.numel() * {"bf16": 2, "f32": 4, "i64": 8}[kind]
            records[name] = dict(dtype=kind, shape=list(value.shape), offset=offset, size=size)
            offset += binary.align(size)
        header = binary.json_bytes(dict(format=km.FORMAT, config=asdict(model.c),
                                        meta=model.export_meta, tokenizer_sha256=digest,
                                        mode="bf16", tensors=records))
        start = binary.align(len(header)) + binary.align(len(tok))
        device = model.emb.weight.device
        self.host = torch.zeros(start + offset, dtype=torch.uint8, pin_memory=device.type == "cuda")
        self.raw = memoryview(self.host.numpy())
        self.raw[:len(header)] = header
        self.raw[binary.align(len(header)):binary.align(len(header))+len(tok)] = tok
        self.header_size, self.tokenizer_size = len(header), len(tok)
        self.dest = self.host[start:]
        self.slab = self.dest if device.type == "cpu" else torch.zeros(offset, dtype=torch.uint8, device=device)
        self.copies = {}
        for name, rec in records.items():
            src = state[name].detach()
            dtype = {"bf16": torch.bfloat16, "f32": torch.float32, "i64": torch.long}[rec["dtype"]]
            view = self.slab.narrow(0, rec["offset"], rec["size"]).view(dtype).view(src.shape)
            if name == "frequency":
                view.copy_(src)
                continue
            dsts, srcs = self.copies.setdefault(dtype, ([], []))
            dsts.append(view)
            srcs.append(src)

    @torch.no_grad()
    def write(self, path):
        for dsts, srcs in self.copies.values():
            torch._foreach_copy_(dsts, srcs)
        if self.slab is not self.dest:
            self.dest.copy_(self.slab)
        checksum = hashlib.sha256(self.raw).digest()
        prefix = binary.PREFIX.pack(binary.MAGIC, 1, self.header_size, binary.PREFIX.size + len(self.raw),
                                    self.tokenizer_size, checksum)
        # This is a private throwaway image. Rust independently checks its SHA-256 on open.
        with Path(path).open("wb") as target:
            target.write(prefix)
            if target.write(self.raw) != len(self.raw):
                raise OSError("short KORA1 write")
        return checksum.hex()


def scratch_dir(model):
    size = 2 * sum(p.numel() for p in model.parameters()) + (64 << 20)
    for name in ("/dev/shm", "/tmp"):
        if os.name == "posix" and Path(name).is_dir() and shutil.disk_usage(name).free > size:
            return name
    return None


class NativeRollout:
    def __init__(self, model, tokenizer, batch=32, *, executable=None, device="cuda", scratch=None):
        self.writer = ImageWriter(model, tokenizer)
        self.batch, self.device = batch, device
        self.executable = Path(executable or RS / "target/release/kora-rs").resolve()
        if not self.executable.is_file():
            raise FileNotFoundError(self.executable)
        self.temp = tempfile.TemporaryDirectory(prefix="kora-", dir=scratch or scratch_dir(model))
        self.home = Path(self.temp.name)
        self.image = self.home / "policy.bin"
        self.last = {}

    def close(self):
        self.temp.cleanup()

    def refresh(self):
        start = time.perf_counter()
        self.writer.write(self.image)
        self.last = {"image_s": time.perf_counter() - start, "image_bytes": self.image.stat().st_size}

    def generate(self, prompts, samples, budget, temperature, top_p, seed, *, spec=False, stops=STOPS):
        if not self.image.is_file():
            raise RuntimeError("refresh the policy image before generating")
        source, out = self.home / "prompts.jsonl", self.home / "outputs.jsonl"
        with source.open("w", encoding="utf8") as f:
            for i, ids in enumerate(prompts):
                f.write(json.dumps(dict(id=i, ids=ids, stops=list(stops), seed=row_seed(seed, i))) + "\n")
        cmd = [self.executable, "batch-gen", "--model", self.image, "--device", self.device,
               "--in", source, "--out", out, "--batch", self.batch, "--max-tokens", budget,
               "--temperature", temperature, "--top-p", top_p, "--seed", seed,
               "--n-samples", samples, "--max-user-copy-run", 0]
        if self.device == "cuda":
            cmd.append("--cuda-graph")
        if spec:
            cmd.append("--spec")
        start = time.perf_counter()
        proc = subprocess.run(list(map(str, cmd)), capture_output=True, encoding="utf8", timeout=3600)
        if proc.returncode:
            raise RuntimeError("native generation failed: " + proc.stderr[-600:])
        results = [json.loads(s) for s in out.read_text(encoding="utf8").splitlines()]
        self.last.update(json.loads(proc.stderr.strip().splitlines()[-1]),
                         wall_s=time.perf_counter() - start)
        if len(results) != len(prompts) * samples:
            raise RuntimeError("native rollout lost samples")
        for index, row in enumerate(results):
            i, j = divmod(index, samples)
            expected_seed = sample_seed(row_seed(seed, i), j)
            if (row["id"] != i or row.get("sample", 0) != j or row.get("seed", expected_seed) != expected_seed
                    or not 1 <= len(row["ids"]) <= budget):
                raise RuntimeError("invalid native rollout ordering or length")
        return [r["ids"] for r in results]


class BatchedCache(km.Cache):
    """Expand only storage. Reuse Kora's actual KV writes, masks, RoPE, blocks and pointer."""

    def __init__(self, model, batch, length):
        c, device = model.c, model.emb.weight.device
        self.model, self.pos, self.start = model, 0, 0
        self.serial = self.transaction = False
        self.last_key = self.last_alignment = None
        self.ids = torch.full((batch, length + 3), km.MISSING, dtype=torch.long, device=device)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.kv = torch.empty((c.layers, 2, batch, c.kv, length, c.head), dtype=dtype, device=device)
        if model.pointer is not None:
            self.copy_kv = torch.empty((2, batch, length, 64 * model.pointer.heads),
                                       dtype=dtype, device=device)


@torch.inference_mode()
def cached_step(model, ids, cache):
    # Model.features intentionally restricts its transactional decoder to batch one.
    # This non-speculative adapter keeps exactly the production layer ordering.
    if (model.training or cache.model is not model or ids.shape[0] != cache.ids.shape[0]
            or cache.pos + ids.shape[1] > cache.kv.shape[-2]):
        raise ValueError("invalid rollout cache")
    a, b = km.history_ids(ids, cache)
    rel, allowed = km.masks(ids, cache, None)
    rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
    x = model.emb(ids)
    mem = model.memory(a, b, ids) if model.memory is not None else None
    anchors = value0 = None
    for i, block in enumerate(model.layers):
        route = None
        if model.depth:
            if i % model.c.depth_stride == 0:
                anchor = F.rms_norm(x.float(), (model.c.d,), eps=1e-5).unsqueeze(-2)
                anchors = anchor if i == 0 else torch.cat((anchors, anchor), -2)
            if i:
                route = model.depth[str(i)]
                x, _ = route(x, anchors)
        if model.memory is not None and i in model.c.static_layers:
            x = model.memory.inject(x, mem, model.c.static_layers.index(i))
        if str(i) in model.semantic:
            x = model.semantic[str(i)](x, {}, model.bank)
        x, value0 = block(x, rope, allowed, cache, i, value0, route)
    h = model.final(x)
    pointer = None
    if model.pointer is not None:
        p = model.pointer(h, ids, a, b, allowed, cache)
        pointer = {k: (v[:, -1:] if k != "src" and v.ndim >= 2 else v) for k, v in p.items()}
    cache.pos += ids.shape[1]
    return km.full_probs(model.head(h[:, -1:]), pointer)[:, 0]


def draw(probs, temperature, top_p, randoms):
    if temperature == 0:
        return probs.argmax(-1)
    weights = (probs / probs.amax(-1, keepdim=True)).pow(1.0 / temperature)
    masses = (weights.double() * (1 << 46)).long()
    if top_p < 1:
        order = weights.argsort(dim=1, descending=True, stable=True)
        ranked = masses.gather(1, order)
        limit = (ranked.sum(1, keepdim=True).double() * top_p).ceil().long().clamp_min(1)
        ranked.masked_fill_(ranked.cumsum(1) - ranked >= limit, 0)
        masses.scatter_(1, order, ranked)
    cdf = masses.cumsum(1)
    total = cdf[:, -1]
    target = torch.minimum((randoms * total).long(), total - 1)
    return (cdf <= target[:, None]).sum(1)


class TorchRollout:
    def __init__(self, model, batch=32):
        self.model, self.batch, self.last = model, batch, {}

    def close(self):
        pass

    def refresh(self):
        self.model.eval()

    @torch.inference_mode()
    def generate(self, prompts, samples, budget, temperature, top_p, seed, *, spec=False, stops=STOPS):
        if spec:
            raise ValueError("use native Kora for speculative verification")
        if not math_valid(temperature, top_p) or not prompts or min(samples, budget, self.batch) < 1:
            raise ValueError("invalid rollout settings")
        if any(not p or p[0] != km.BOS or len(p) + budget > self.model.c.context for p in prompts):
            raise ValueError("expected bounded BOS prompts")
        rows = [(p, sample_seed(row_seed(seed, i), j)) for i, p in enumerate(prompts) for j in range(samples)]
        all_rows = []
        start = time.perf_counter()
        device = self.model.emb.weight.device
        for offset in range(0, len(rows), self.batch):
            part = rows[offset:offset + self.batch]
            width = max(len(p) for p, _ in part)
            ids = torch.tensor([[km.BOS] * (width - len(p)) + p for p, _ in part], device=device)
            cache = BatchedCache(self.model, len(part), width + budget)
            randoms = torch.tensor([[uniform(s, j) for _, s in part] for j in range(budget)],
                                   device=device, dtype=torch.float64)
            end_ids = torch.tensor(list(stops), device=device, dtype=torch.long)
            done = torch.zeros(len(part), device=device, dtype=torch.bool)
            output = []
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for j in range(budget):
                    probs = cached_step(self.model, ids, cache)
                    chosen = draw(probs, temperature, top_p, randoms[j])
                    output.append(chosen)
                    done |= (chosen[:, None] == end_ids).any(1)
                    ids = torch.where(done, km.BOS, chosen)[:, None]
                    if (j + 1) % 8 == 0 and bool(done.all()):
                        break
            for tokens in torch.stack(output, 1).tolist():
                end = next((i + 1 for i, v in enumerate(tokens) if v in stops), len(tokens))
                all_rows.append(tokens[:end])
        elapsed = time.perf_counter() - start
        n = sum(map(len, all_rows))
        self.last = dict(wall_s=elapsed, tokens=n, tok_s=n / max(1e-9, elapsed))
        return all_rows


def native_smoke(model, tokenizer, executable, batch, *, device="cuda", scratch=None):
    """Check graph repeats on the actual uploaded weights before the expensive training loop."""
    engine = NativeRollout(model, tokenizer, batch, executable=executable, device=device, scratch=scratch)
    prompts = [[0, 3, 35, 40, 35, 40, 5, 4], [0, 20, 0, 3, 57, 57, 5, 4]]
    try:
        engine.refresh()
        greedy = engine.generate(prompts, 1, 16, 0., 1., 42, stops=[])
        spec = engine.generate(prompts, 1, 16, 0., 1., 42, spec=True, stops=[])
        engine.device = "cpu"
        oracle = engine.generate(prompts, 1, 16, 0., 1., 42, stops=[])
        if greedy != spec or greedy != oracle:
            raise RuntimeError("native greedy, speculative or CPU parity failed")
        engine.device = device
        count = min(batch, 64)
        sample_prompts = [prompts[i % 2] for i in range(count)]
        first = engine.generate(sample_prompts, 1, 32, .8, .95, 209, stops=[])
        repeat = engine.generate(sample_prompts, 1, 32, .8, .95, 209, stops=[])
        if repeat != first:
            raise RuntimeError("native seeded sampling is not reproducible")
        return dict(greedy_spec_cpu_exact=True, sampled_repeat_exact=True, batch=count,
                    tokens=sum(map(len, first)), decode_tok_s=engine.last["decode_tok_s"],
                    including_prefill_tok_s=engine.last["tok_s"], image_s=engine.last["image_s"])
    finally:
        engine.close()


def math_valid(temperature, top_p):
    return 0 <= temperature < float("inf") and 0 < top_p <= 1
