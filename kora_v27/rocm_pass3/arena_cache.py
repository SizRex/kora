"""Read or import the pinned 256 MiB arena generation, including for the 64 MiB prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "local_cache_v7"
CACHE_SHA = "66b98126c881d579a0c65f21091cff7f440967038c64c8603a2264b7ca6b3178"
SCHEDULES = {
    64: ("065ca990fe19ae602c793e9de6993dc4ac9f8fcf880daf8eb3a6dbe3c02ff3a3", 1372, 16576137),
    256: ("cd745aacb685325a8d8710717b39168d374fdcbdf8d89dfa989897bd4e16f94f", 5368, 65830590),
}


def cache_root(value=None):
    return Path(value if value is not None else os.environ.get("KORA_CACHE_ROOT", DEFAULT)).absolute()


def add_cache_argument(parser):
    parser.add_argument("--cache-root", type=Path, help="Local 256 MiB cache root or immutable generation directory")


def select_cache(args):
    # Subprocesses use the exact same absolute path even when their working directory changes.
    root = cache_root(args.cache_root)
    os.environ["KORA_CACHE_ROOT"] = str(root)
    return root


def generation(data, root=None, mib=256):
    path = cache_root(root)
    help_text = (
        f"Expected {path / 'current_256.json'} and v1_<digest>/, or index.json + index.sha256. "
        f"Import a permitted 256 MiB export with python -B arena_cache.py --import-from EXPORT "
        f'--cache-root "{path}" from kora_v27/rocm_pass3. '
        f"cache_digest={CACHE_SHA}, schedule_sha={SCHEDULES[mib][0]} ({mib} MiB, seed 4829)."
    )
    try:
        location = data.generation_paths(path, 256)
        if location is None:
            raise ValueError("missing cache pointer or generation")
        directory, digest = location
        if digest != CACHE_SHA:
            raise ValueError(f"unexpected cache digest {digest}")
        return directory, digest, data.read_generation(directory, digest, 256)
    except ModuleNotFoundError as exc:
        if exc.name != "tokenizers":
            raise
        raise ValueError(f"Install tokenizers==0.22.2 for real data. {help_text}") from exc
    except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid arena cache: {exc}. {help_text}") from exc


def load(data, mib=64, seed=4829, root=None):
    if mib not in SCHEDULES:
        raise ValueError("choose a 64 MiB complete-document prefix or the 256 MiB generation")
    directory, digest, (tok, train, val, bench, meta) = generation(data, root, mib)
    table = data.byte_table(tok)
    lengths = np.asarray(list(map(len, table)), dtype=np.int64)
    if mib < 256:
        for domain, docs in train.items():
            n, goal = 0, (mib << 20) * data.MIX[domain] // 100
            for i, doc in enumerate(docs):
                n += int(lengths[doc].sum())
                if n >= goal:
                    train[domain] = docs[:i + 1]
                    break
    sched = data.PackedSchedule(train, batch=12, context=1024, seed=seed)
    if seed == 4829 and (sched.sha256, sched.steps, sched.tokens) != SCHEDULES[mib]:
        raise ValueError(f"Schedule mismatch for {directory}: cache_digest={digest}, "
                         f"schedule_sha={sched.sha256}, expected {SCHEDULES[mib]}")
    sched.cache_digest, sched.mib = digest, mib
    return dict(cache_dir=directory, cache_digest=digest, tok=tok, lengths=lengths, table=table,
                train=train, val=val, bench=bench, meta=meta, sched=sched)


def document_ids(validation):
    """Stable ordered IDs, including domain, position and a hash of the token sequence."""
    return {domain: [f"{domain}-{i}-" + hashlib.sha256(np.asarray(doc, dtype="<u2").tobytes()).hexdigest()
                     for i, doc in enumerate(docs)] for domain, docs in validation.items()}


def import_generation(data, source, destination):
    directory, digest, _ = generation(data, source)
    destination = cache_root(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new --cache-root for import, or verify an existing one without --import-from")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "cache"
        target = staged / ("v1_" + digest)
        target.mkdir(parents=True)
        for name in sorted(data.CACHE_FILES | {"index.json"}):
            shutil.copyfile(directory / name, target / name)
        (target / "index.sha256").write_text(digest + "\n", encoding="ascii")
        (staged / "current_256.json").write_text(json.dumps({"sha256": digest}), encoding="ascii")
        load(data, 256, root=staged)
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_cache_argument(parser)
    parser.add_argument("--import-from", type=Path, help="Read-only export root or generation to copy")
    parser.add_argument("--mib", type=int, choices=SCHEDULES, nargs="+", default=[64, 256])
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "kora_v25"))
    import torch
    import v11_data

    torch.set_num_threads(2)
    try:
        if args.import_from:
            import_generation(v11_data, args.import_from, args.cache_root)
        for mib in args.mib:
            s = load(v11_data, mib, root=args.cache_root)["sched"]
            print(f"PASS {mib} MiB: cache_digest={s.cache_digest} schedule_sha={s.sha256} "
                  f"steps={s.steps} tokens={s.tokens}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
