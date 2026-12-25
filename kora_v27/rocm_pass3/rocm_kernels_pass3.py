"""CPU-only ELF qualification and guarded, cache-only HIP loading on gfx1100."""

from __future__ import annotations

import argparse
import ast
import ctypes as ct
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SDK = Path(sys.prefix) / "Lib/site-packages/_rocm_sdk_core"
CACHE = ROOT / ".hip_cache_pass3"
WORK = ROOT / "work_pass3"
SRC = ROOT / "rocm_ops_pass3.hip"
FLAGS = [
    "--genco",
    "--offload-arch=gfx1100",
    "-std=c++17",
    "-O3",
    "-ffp-contract=off",
    f"--rocm-path={SDK}",
    f"--rocm-device-lib-path={SDK / 'lib/llvm/amdgcn/bitcode'}",
    f"-I{SDK / 'include'}",
]
ABI = {
    "copy_forward": ("PPPPPPiiiii", 256),
    "copy_adjoint": ("PPPPPPPPPPiiiiii", 256),
    "copy_combine": ("PPPPPPPiiiiii", 256),
    "copy_ce": ("PPPPPPPPPPPf", 256),
    "engram": ("PPPPPii", 256),
    "true_trace": ("PPPi", 256),
    "balance_momentum": ("PPPPiiff", 256),
    "balance_sweep": ("PPPPPPiiif", 256),
    "balance_columns": ("PPi", 256),
    "gram_poly": ("PPPi", 128),
    "gqa_forward": ("PPPPPPPPi", 128),
    "gqa_delta": ("PPPPPPi", 256),
    "gqa_dq": ("PPPPPPPP", 128),
    "gqa_dkv": ("PPPPPPPPP", 128),
    "up_squared": ("PPPPP", 128),
    "down_squared": ("PPPP", 128),
    "relu_square": ("PPPii", 256),
    "hc_canon": ("P" * 12 + "iii", 256),
    "hc_canon_grad": ("P" * 19 + "iii", 256),
    "semantic_select": ("PPPPPPPi", 128),
    "semantic_grad": ("PPPPPi", 256),
    "sem_read": ("PPPPi", 256),
    "sem_read_grad": ("PPPPPPi", 256),
    "bank_adjoint": ("P" * 11 + "iii", 256),
    "router_choices": ("PPPPi", 256),
}
WMMA = {"gram_poly", "gqa_forward", "gqa_dq", "gqa_dkv", "up_squared", "down_squared"}


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def dump(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(values, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def check(test, why):
    if not test:
        raise ValueError(why)


def elf(data):
    prefix = b"__CLANG_OFFLOAD_BUNDLE__"
    check(data.startswith(prefix), "expected a HIP bundle")
    (count,) = struct.unpack_from("<Q", data, len(prefix))
    i = len(prefix) + 8
    images = []
    for _ in range(count):
        off, size, n = struct.unpack_from("<QQQ", data, i)
        i += 24
        target = data[i : i + n]
        i += n
        if size:
            check(target.endswith(b"amdgcn-amd-amdhsa--gfx1100") and off + size <= len(data), target)
            images.append(data[off : off + size])
    check(len(images) == 1, "ambiguous HIP image")
    b = images[0]
    check(b[:6] == b"\x7fELF\x02\x01" and b[18:20] == b"\xe0\x00", "expected AMDGPU ELF64")
    return b


def metadata(b):
    try:
        import msgpack
    except ImportError:
        from pip._vendor import msgpack
    (start,) = struct.unpack_from("<Q", b, 40)
    stride, count = struct.unpack_from("<HH", b, 58)
    for i in range(count):
        sec = struct.unpack_from("<IIQQQQIIQQ", b, start + i * stride)
        if sec[1] != 7:
            continue
        off, length = sec[4:6]
        end = off + length
        while off < end:
            n, size, kind = struct.unpack_from("<III", b, off)
            name = b[off + 12 : off + 12 + n]
            off += 12 + ((n + 3) & ~3)
            if name == b"AMDGPU\0" and kind == 32:
                check(off + size <= end, "truncated metadata")
                return msgpack.unpackb(b[off : off + size], raw=False)
            off += (size + 3) & ~3
    raise ValueError("no AMDGPU metadata")


def inspect_object(path, abi, wmma):
    b = elf(path.read_bytes())
    meta = metadata(b)
    check(meta["amdhsa.target"].endswith("--gfx1100"), "wrong ISA")
    proc = subprocess.run(
        [SDK / "lib/llvm/bin/llvm-objdump.exe", "-d", "-"],
        input=b,
        capture_output=True,
        timeout=60,
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    chunks = re.split(r"(?m)^[0-9a-f]+ <([^>]+)>:\s*", proc.stdout.decode("utf-8", "replace"))
    insns = dict(zip(chunks[1::2], chunks[2::2], strict=True))
    stats = {}
    for rec in meta["amdhsa.kernels"]:
        name = rec[".name"]
        check(name in abi and name in insns and name not in stats, "unknown or duplicate " + name)
        sig, threads = abi[name]
        args = [v for v in rec.get(".args", ()) if not v[".value_kind"].startswith("hidden_")]
        check(len(sig) == len(args), (name, sig, args))
        pos = 0
        for kind, a in zip(sig, args, strict=True):
            size = 8 if kind == "P" else 4
            pos = (pos + size - 1) & -size
            mode = "global_buffer" if kind == "P" else "by_value"
            check((a[".offset"], a[".size"], a[".value_kind"]) == (pos, size, mode), (name, a))
            pos += size
        check(
            pos <= rec[".kernarg_segment_size"]
            and rec[".wavefront_size"] == 32
            and threads <= rec[".max_flat_workgroup_size"]
            and threads % 32 == 0,
            (name, rec),
        )
        code = insns[name]
        w = code.count("v_wmma_f32_16x16x16_bf16")
        atomic = len(re.findall(r"\b\w+_atomic_\w+", code))
        lds = rec[".group_segment_fixed_size"]
        private = rec[".private_segment_fixed_size"]
        check(not atomic and (w > 0) == (name in wmma) and lds <= 65536, (name, w, atomic, lds))
        check(not rec[".uses_dynamic_stack"] and private == 0, (name, "scratch", private))
        stats[name] = dict(
            args=sig,
            threads=threads,
            wave=32,
            lds=lds,
            private=private,
            vgpr=rec[".vgpr_count"],
            wmma=w,
            atomic=atomic,
            arg_bytes=pos,
        )
    check(stats.keys() == abi.keys(), sorted(abi.keys() - stats.keys()))
    return dict(
        sha256=sha(path.read_bytes()),
        elf_sha256=sha(b),
        target=meta["amdhsa.target"],
        cache_file=path.name,
        symbols=stats,
    )


def baseline():
    old = json.loads((ROOT / "audit_rocm_pass2.json").read_text(encoding="utf-8"))
    src = old["integrity"]["source_sha256"]
    for fn, checksum in src.items():
        check(Path(fn).name == fn and sha((ROOT / fn).read_bytes()) == checksum, "changed " + fn)
    tree = ast.parse((ROOT / "rocm_kernels.py").read_text(encoding="utf-8"))
    abi = next(
        ast.literal_eval(s.value)
        for s in tree.body
        if isinstance(s, ast.Assign) and getattr(s.targets[0], "id", None) == "ABI"
    )
    prev = old["code_object"]
    obj = inspect_object(
        ROOT / ".hip_cache" / prev["cache_file"], abi, {k for k, v in prev["symbols"].items() if v["wmma"]}
    )
    check(prev["sha256"] == obj["sha256"], "changed P2 binary")
    for nm, fields in prev["symbols"].items():
        check(all(obj["symbols"][nm][k] == v for k, v in fields.items()), "P2 ELF mismatch " + nm)
    _dream = (ROOT.parents[1] / "kora_v25") if (ROOT.parents[1] / "kora_v25").is_dir() else (ROOT.parent / "kora_v25_dream")
    deps = {f.name: sha(f.read_bytes()) for f in _dream.glob("v11_*.py")}
    check(
        len(deps) >= 10 and all(old["reference_before"][k] == v for k, v in deps.items()),
        "v11 dependency drift",
    )
    return dict(source_sha256=src, matched_dream_sources=deps, object=obj)


def engine_hash():
    """Fingerprint every component that can change the timed training path."""
    paths = [
        ROOT / name
        for name in (
            "rocm_fast.py",
            "rocm_ops.hip",
            "rocm_kernels.py",
            "rocm_ops_pass3.hip",
            "rocm_kernels_pass3.py",
            "rocm_fast_pass3.py",
            "rocm_copy_pass3.py",
            "rocm_optim_pass3.py",
            "rocm_trunk_pass3.py",
            "batch_pass3.py",
            "attention_pass3.py",
            "semantic_pass3.py",
        )
    ]
    dream = (ROOT.parents[1] / "kora_v25") if (ROOT.parents[1] / "kora_v25").is_dir() else (ROOT.parent / "kora_v25_dream")
    paths.extend(sorted(dream.glob("v11_*.py")))
    paths.extend((dream / "v25_arms.py", dream / "v25_optim.py"))
    return sha(json.dumps({p.name: sha(p.read_bytes()) for p in paths}, sort_keys=True).encode())


def build_id():
    return sha(SRC.read_bytes() + repr((FLAGS, ABI, sorted(WMMA))).encode())


def build():
    source = SRC.read_text(encoding="utf-8")
    # ELF does not distinguish f32 and i32. Check the source prototypes as well.
    for name, (sig, threads) in ABI.items():
        m = re.search(
            r"KERNEL\s+__launch_bounds__\((\d+)(?:,\s*\d+)?\)\s+void\s+" + name + r"\s*\(([^)]*)\)", source
        )
        check(m is not None, "missing definition " + name)
        kinds = "".join("P" if "*" in arg else "f" if "float" in arg else "i" for arg in m[2].split(","))
        check((kinds, int(m[1])) == (sig, threads), (name, sig, kinds, threads, m[1]))
    key = build_id()
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (key + ".hsaco")
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=CACHE) as wd:
            target = Path(wd) / "pass3.hsaco"
            proc = subprocess.run(
                [SDK / "bin/hipcc.exe", *FLAGS, SRC, "-o", target],
                env=dict(os.environ, HIP_PATH=str(SDK), ROCM_PATH=str(SDK), TMP=wd, TEMP=wd),
                cwd=ROOT,
                timeout=180,
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
                check=False,
            )
            if proc.returncode:
                raise RuntimeError((proc.stdout + proc.stderr).decode("utf-8", "replace")[:4000])
            check(build_id() == key, "changed during compilation")
            target.rename(path)
    audit = inspect_object(path, ABI, WMMA)
    audit.update(source_sha256=sha(SRC.read_bytes()), flags=FLAGS, key=key)
    dump(path.with_suffix(".json"), audit)
    return audit


def qualified_path():
    key = build_id()
    path = CACHE / (key + ".hsaco")
    report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    check(report["key"] == key and sha(path.read_bytes()) == report["sha256"], "changed P3 object")
    return path


@lru_cache(maxsize=1)
def module():
    import torch

    import rocm_kernels

    dev = torch.cuda.get_device_properties(0)
    check(
        torch.version.hip and dev.gcnArchName.split(":")[0] == "gfx1100" and torch.cuda.current_device() == 0,
        "unqualified device",
    )
    return rocm_kernels.Module(qualified_path())


def launch(name, grid, *args):
    import torch

    kinds, threads = ABI[name]
    dims = (grid, 1, 1) if isinstance(grid, int) else grid
    check(
        len(args) == len(kinds)
        and len(dims) == 3
        and 0 < min(dims)
        and max(dims[1:]) <= 65535
        and dims[0] <= 2**24,
        (name, dims),
    )
    lib = module()
    if lib.guard is not None:
        lib.guard.before(name, dims, threads, args)
    fn = lib.symbols.get(name)
    if fn is None:
        fn = ct.c_void_p()
        lib.check(lib.api.hipModuleGetFunction(ct.byref(fn), lib.module, name.encode()))
        lib.symbols[name] = fn
    params = []
    for k, v in zip(kinds, args, strict=True):
        if (
            k == "P"
            and isinstance(v, torch.Tensor)
            and v.is_cuda
            and v.device.index == 0
            and v.is_contiguous()
            and v.numel()
        ):
            params.append(ct.c_void_p(v.data_ptr()))
        elif k == "i" and type(v) is int and -(2**31) <= v < 2**31:
            params.append(ct.c_int(v))
        elif k == "f" and type(v) is float:
            params.append(ct.c_float(v))
        else:
            raise TypeError(f"{name} expected contiguous cuda:0 or {k}, got {type(v).__name__}")
    pointers = (ct.c_void_p * len(params))(*(ct.addressof(i) for i in params))
    stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
    lib.check(lib.api.hipModuleLaunchKernel(fn, *dims, threads, 1, 1, 0, stream, pointers, None))
    if lib.guard is not None:
        lib.guard.after(name, dims, threads, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    base = baseline()
    dump(WORK / "baseline.json", base)
    print(
        "Pass 2",
        len(base["object"]["symbols"]),
        "verified kernels,",
        len(base["matched_dream_sources"]),
        "matched v11 sources",
    )
    if args.build:
        result = build()
        print(result["key"])
        for name, spec in result["symbols"].items():
            print(name, "VGPR", spec["vgpr"], "LDS", spec["lds"], "WMMA", spec["wmma"])
