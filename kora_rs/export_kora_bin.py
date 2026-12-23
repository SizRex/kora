"""Write a self-contained, little-endian KORA1 inference image. CPU only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

import torch

MAGIC = b"KORA1\0\0\0"
PREFIX = struct.Struct("<8sIIQQ32s")
FORMAT = "kora-150m-v1"
ROUTING = {"b1", "b2", "ema1", "ema2"}
SPECIAL = [
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<think>",
    "</think>",
]


def align(n):
    return (n + 63) & ~63


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(header):
    return json.dumps(
        header, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def storage(name, tensor, mode):
    if name == "frequency":
        return "i64"
    if not tensor.is_floating_point():
        raise ValueError(f"{name}: expected floating point weights")
    if mode == "fp32" or (name.startswith("semantic.") and name.rsplit(".", 1)[-1] in ROUTING):
        return "f32"
    return "q8" if mode == "q8" and tensor.ndim == 2 else "bf16"


def raw(tensor):
    return memoryview(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy())


def encoded(tensor, dtype):
    if dtype == "i64":
        yield raw(tensor.long())
        return
    if not torch.isfinite(tensor).all():
        raise ValueError("nonfinite model tensor")
    if dtype != "q8":
        dest = tensor.to(torch.float32 if dtype == "f32" else torch.bfloat16)
        if not torch.isfinite(dest).all():
            raise ValueError("storage dtype overflow")
        yield raw(dest)
        return
    # Row-major int8, then a separately aligned FP32 scale for each row.
    # Chunking bounds peak conversion memory even for the 262144 x 64 table.
    scales = []
    for rows in tensor.split(max(1, (1 << 20) // tensor.size(1))):
        x = rows.float()
        s = x.abs().amax(dim=1) / 127
        s.masked_fill_(s == 0, 1)
        scales.append(s)
        yield raw((x / s[:, None]).round_().clamp_(-127, 127).to(torch.int8))
    yield bytes(align(tensor.numel()) - tensor.numel())
    yield raw(torch.cat(scales))


def load_export(path):
    try:
        return torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    except RuntimeError as err:
        if "mmap" not in str(err):
            raise
        return torch.load(path, weights_only=True, map_location="cpu")


def export(weights, tokenizer, out, mode="bf16"):
    if sys.byteorder != "little" or mode not in ("bf16", "fp32", "q8"):
        raise ValueError("KORA1 needs a little-endian host and bf16, fp32 or q8")
    weights, tokenizer, out = map(Path, (weights, tokenizer, out))
    if out.resolve() in (weights.resolve(), tokenizer.resolve()):
        raise ValueError("output would overwrite an input")
    obj = load_export(weights)
    if obj.get("format") != FORMAT:
        raise ValueError("expected kora-150m-v1")
    cfg = obj["config"]
    tok = tokenizer.read_bytes()
    meta = dict(obj.get("meta", {}))
    if meta.get("tokenizer_sha256", sha(tok)) != sha(tok):
        raise ValueError("tokenizer SHA-256 mismatch")
    tok_json = json.loads(tok)
    vocab = tok_json["model"]["vocab"]
    if (
        tok_json["model"]["type"] != "BPE"
        or len(vocab) != cfg["vocab"]
        or [vocab.get(s) for s in SPECIAL] != list(range(8))
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError("wrong Kora tokenizer or special IDs")
    meta["tokenizer_sha256"] = sha(tok)
    tensors = dict(obj["model"])
    if obj.get("frequency") is not None:
        if tuple(obj["frequency"].shape) != (cfg["vocab"],):
            raise ValueError("bad frequency vector")
        tensors["frequency"] = obj["frequency"]
    if tuple(tensors["emb.weight"].shape) != (cfg["vocab"], cfg["d"]):
        raise ValueError("wrong embedding shape")
    records, offset = {}, 0
    for name, t in sorted(tensors.items()):
        dtype = storage(name, t, mode)
        if not t.numel():
            raise ValueError(f"empty tensor {name}")
        size = (
            align(t.numel()) + 4 * t.shape[0]
            if dtype == "q8"
            else t.numel() * {"bf16": 2, "f32": 4, "i64": 8}[dtype]
        )
        records[name] = dict(dtype=dtype, shape=list(t.shape), offset=offset, size=size)
        offset += align(size)
    header = json_bytes(
        dict(format=FORMAT, config=cfg, meta=meta, tokenizer_sha256=sha(tok), mode=mode, tensors=records)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".partial", delete=False) as f:
            tmp = Path(f.name)
            f.write(bytes(PREFIX.size))
            digest = hashlib.sha256()

            def write(data):
                f.write(data)
                digest.update(data)

            def pad():
                write(bytes(align(f.tell()) - f.tell()))

            write(header)
            pad()
            write(tok)
            pad()
            base = f.tell()
            for name, desc in records.items():
                if f.tell() != base + desc["offset"]:
                    raise ValueError("bad tensor alignment")
                for piece in encoded(tensors[name], desc["dtype"]):
                    write(piece)
                if f.tell() != base + desc["offset"] + desc["size"]:
                    raise ValueError(f"size mismatch for {name}")
                pad()
            length = f.tell()
            f.seek(0)
            prefix = PREFIX.pack(MAGIC, 1, len(header), length, len(tok), digest.digest())
            f.write(prefix)
            f.flush()
            os.fsync(f.fileno())
        with tmp.open("rb") as f:
            if (
                f.read(PREFIX.size) != prefix
                or tmp.stat().st_size != length
                or hashlib.file_digest(f, "sha256").digest() != digest.digest()
            ):
                raise OSError("KORA1 readback checksum mismatch")
        os.replace(tmp, out)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return dict(
        file=str(out),
        bytes=length,
        payload_sha256=digest.hexdigest(),
        tokenizer_sha256=sha(tok),
        tensors=len(records),
        mode=mode,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", "--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("kora.bin"))
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--q8", action="store_true")
    formats.add_argument("--fp32", action="store_true", help="retain FP32 for parity tests")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    mode = "q8" if args.q8 else ("fp32" if args.fp32 else "bf16")
    print(json.dumps(export(args.weights, args.tokenizer, args.out, mode)))


if __name__ == "__main__":
    main()
