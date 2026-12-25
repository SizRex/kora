"""Recover the RLVR worker's SFT inputs from the published v0.1.0 Instruct BF16 image on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

for variable in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[variable] = ""
os.environ["OMP_NUM_THREADS"] = "2"

import torch

import kora_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kora_rs"))
from export_kora_bin import MAGIC, PREFIX, align, export

IMAGE_SHA = "5c4de347ae13adaa3e13c212e554d47513a49bee8192b2c71bbf0185c0203ff4"
TOKENIZER_SHA = "e23b53f061b4ddd92e730108df0cd8ad8f5af23b307e90e67c87decd109d9833"
DTYPES = {"bf16": torch.bfloat16, "f32": torch.float32, "i64": torch.int64}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(image):
    if sys.byteorder != "little":
        raise ValueError("KORA1 needs a little-endian host")
    with image.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != IMAGE_SHA:
            raise ValueError("Expected the unmodified v0.1.0 kora-150m-instruct-bf16.bin")
        stream.seek(0)
        magic, version, js, size, nt, checksum = PREFIX.unpack(stream.read(PREFIX.size))
        if (magic, version, size) != (MAGIC, 1, image.stat().st_size) or hashlib.file_digest(
                stream, "sha256").digest() != checksum:
            raise ValueError("Invalid KORA1 header or checksum")
        stream.seek(PREFIX.size)
        header = json.loads(stream.read(js))
        if header["format"] != kora_model.FORMAT or header["mode"] != "bf16" or header["meta"]["stage"] != "sft":
            raise ValueError("Expected an SFT BF16 policy")
        stream.seek(align(stream.tell()))
        tokenizer = stream.read(nt)
        if not (hashlib.sha256(tokenizer).hexdigest() == header["tokenizer_sha256"]
                == header["meta"]["tokenizer_sha256"] == TOKENIZER_SHA):
            raise ValueError("Tokenizer mismatch")
        start = align(stream.tell())
        state = {}
        for name, rec in header["tensors"].items():
            stream.seek(start + rec["offset"])
            buf = bytearray(rec["size"])
            if stream.readinto(buf) != len(buf):
                raise ValueError(f"Truncated {name}")
            state[name] = torch.frombuffer(buf, dtype=DTYPES[rec["dtype"]]).reshape(rec["shape"])
        return dict(format=kora_model.FORMAT, kind="inference", config=header["config"], meta=header["meta"],
                    frequency=state.pop("frequency"), model=state), tokenizer


def restore(image, dest):
    if dest.exists() or dest.is_symlink():
        raise ValueError("Choose a new destination directory to preserve existing exports")
    torch.set_num_threads(2)
    obj, tokenizer = unpack(image)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "sft"
        stage.mkdir()
        weights, tok = stage / "model_bf16.pt", stage / "tokenizer.json"
        tok.write_bytes(tokenizer)
        torch.save(obj, weights)
        del obj
        model = kora_model.load_model(weights, "cpu")
        if sum(p.numel() for p in model.parameters()) != kora_model.DEFAULT_PARAMS[0]:
            raise ValueError("Unexpected parameter count")
        del model
        check = Path(temp) / "roundtrip.bin"
        export(weights, tok, check, "bf16")
        if digest(check) != IMAGE_SHA:
            raise ValueError("Round-trip KORA1 differs from release")
        print("PASS strict CPU load and BF16 KORA1 round-trip", IMAGE_SHA)
        print("tokenizer.json SHA-256", digest(tok))
        print("reconstructed model_bf16.pt SHA-256", digest(weights))
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        restore(args.image, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
