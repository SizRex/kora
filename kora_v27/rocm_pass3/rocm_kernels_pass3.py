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
SDK = Path(os.environ.get("KORA_ROCM_SDK", Path(sys.prefix) / "Lib/site-packages/_rocm_sdk_core")).resolve()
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


# Explicit compilation-unit IDs make the public build independent of absolute source paths.
# These are distinct from the original path-derived ELF symbol names. Both full hashes are pinned.
CUID = {"rocm_ops.hip": "a8595aecfd2eea40", "rocm_ops_pass3.hip": "bb77dd06a1446164"}
PORT_P2_SHA = "dc4170a346f533b8d07eb5cc022a5f4838282012bf5a476353318b73e988b2ec"
PORT_P3_SHA = "ed9c221aef0193fc2765b9433e3c8ad522066c8539f934313dd6489d7eeff778"
PORT_P2 = ROOT / ".hip_cache" / (PORT_P2_SHA + ".hsaco")
AUDIT_SHA = "d250036a6365ad5369370fc27413172fc0f015ec2c5b25d311b2c655f02e76c5"


def require_sdk():
    version = SDK / ".info/version"
    check(version.is_file() and version.read_text().strip() == "7.2.1"
          and (SDK / "bin/hipcc.exe").is_file() and (SDK / "lib/llvm/bin/llvm-objdump.exe").is_file(),
          "Install the Windows rocm-sdk-core 7.2.1 wheel or set KORA_ROCM_SDK to its _rocm_sdk_core directory.")


def pass2_sources():
    """Check all original hashes or explicitly enumerated, LF-normalized port replacements."""
    raw = (ROOT / "audit_rocm_pass2.json").read_bytes()
    check(sha(raw) == AUDIT_SHA, "changed historical Pass 2 audit")
    old = json.loads(raw)
    historical = old["integrity"]["source_sha256"]
    manifest = json.loads((ROOT / "pass2_port.json").read_text(encoding="utf-8"))
    changes = manifest["ported_sources"]
    check(manifest["historical_audit_lf_sha256"] == AUDIT_SHA and set(changes) <= historical.keys(),
          "unrecognized Pass 2 port manifest")
    src = {}
    for fn, checksum in historical.items():
        check(Path(fn).name == fn, "bad source filename")
        if fn in changes:
            check(changes[fn]["historical_sha256"] == checksum, "changed historical checksum " + fn)
            checksum = changes[fn]["public_sha256"]
        src[fn] = sha((ROOT / fn).read_bytes())
        check(src[fn] == checksum, "changed " + fn)
    check(src["rocm_ops.hip"] == old["code_object"]["source_sha256"], "changed P2 kernel source")
    for fn, digest in manifest["dependencies"].items():
        file = (ROOT.parents[1] / fn).resolve()
        check(file.is_relative_to(ROOT.parents[1]) and sha(file.read_bytes()) == digest, "changed " + fn)
    tree = ast.parse((ROOT / "rocm_kernels.py").read_text(encoding="utf-8"))
    values = {s.targets[0].id: ast.literal_eval(s.value) for s in tree.body
              if isinstance(s, ast.Assign) and getattr(s.targets[0], "id", None)
              in {"ABI", "SOURCE_SHA256", "QUALIFIED_OBJECT", "OBJECT_SHA256"}}
    prev = old["code_object"]
    check(values["SOURCE_SHA256"] == prev["source_sha256"] and values["OBJECT_SHA256"] == prev["sha256"]
          and values["QUALIFIED_OBJECT"] == prev["cache_file"], "P2 launcher checksum mismatch")
    abi = values["ABI"]
    check(abi == {k: (v["args"], v["threads"]) for k, v in prev["symbols"].items()},
          "P2 launcher ABI mismatch")
    dream = ROOT.parents[1] / "kora_v25"
    deps = {f.name: sha(f.read_bytes()) for f in dream.glob("v11_*.py")}
    check(len(deps) == 17 and all(old["reference_before"].get(k) == v for k, v in deps.items()),
          "v11 dependency drift")
    return dict(source_sha256=src, historical_source_sha256=historical, matched_dream_sources=deps), prev, abi


def pass2_path(historical_name, historical_sha):
    historical = ROOT / ".hip_cache" / historical_name
    if historical.exists():
        check(sha(historical.read_bytes()) == historical_sha, "changed historical P2 binary")
    if PORT_P2.is_file():
        check(sha(PORT_P2.read_bytes()) == PORT_P2_SHA, "changed public P2 binary")
        return PORT_P2, PORT_P2_SHA, "portable"
    check(historical.is_file(), "Missing Pass 2 object. Run qualify_pass3.py --cpu-only --rebuild.")
    return historical, historical_sha, "historical"


def baseline(*, rebuild=False):
    """Verify the exact binary for the selected build and all historical ELF constraints."""
    result, prev, abi = pass2_sources()
    if rebuild:
        compile_object(ROOT / "rocm_ops.hip", PORT_P2, PORT_P2_SHA)
    path, expected, origin = pass2_path(prev["cache_file"], prev["sha256"])
    require_sdk()
    obj = inspect_object(path, abi, {k for k, v in prev["symbols"].items() if v["wmma"]})
    check(expected == obj["sha256"], "changed P2 binary")
    result.update(object_origin=origin, historical_object_sha256=prev["sha256"])
    for nm, fields in prev["symbols"].items():
        check(all(obj["symbols"][nm][k] == v for k, v in fields.items()), "P2 ELF mismatch " + nm)
    return dict(result, object=obj)


def engine_hash():
    """Fingerprint every component that can change the timed training path."""
    paths = [
        ROOT / name
        for name in (
            "arena_cache.py",
            "pass2_port.json",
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
    dream = ROOT.parents[1] / "kora_v25"
    paths.extend(sorted(dream.glob("v11_*.py")))
    paths.extend((dream / "v25_arms.py", dream / "v25_optim.py"))
    return sha(
        json.dumps(
            {p.name: sha(p.read_bytes().replace(b"\r\n", b"\n")) for p in paths},
            sort_keys=True,
        ).encode()
    )


def build_id():
    # SDK directory names must not change the identity of the compiled image.
    flags = tuple(flag.replace(str(SDK), "<SDK>") for flag in FLAGS)
    return sha(SRC.read_bytes() + repr((flags, CUID, PORT_P3_SHA, ABI, sorted(WMMA))).encode())


def compile_object(source, path, expected_sha=None):
    """Offline code generation for an explicit architecture. Never load a HIP runtime."""
    require_sdk()
    before = source.read_bytes()
    path.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as wd:
        target = Path(wd) / "ops.hsaco"
        proc = subprocess.run(
            [SDK / "bin/hipcc.exe", *FLAGS, "-cuid=" + CUID[source.name], source, "-o", target],
            env=dict(os.environ, HIP_PATH=str(SDK), ROCM_PATH=str(SDK), TMP=wd, TEMP=wd,
                     HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES=""),
            cwd=ROOT, timeout=180, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if proc.returncode or not target.is_file():
            raise RuntimeError((proc.stdout + proc.stderr).decode("utf-8", "replace")[:4000])
        check(before == source.read_bytes(), "changed during compilation")
        if expected_sha:
            check(sha(target.read_bytes()) == expected_sha, "Recompiled object differs from its pinned digest")
        # A conflicting cache entry is an integrity failure. Never replace a live image.
        if path.exists():
            check(path.read_bytes() == target.read_bytes(), "inconsistent binary in " + path.name)
        else:
            target.rename(path)


def check_prototypes():
    source = SRC.read_text(encoding="utf-8")
    # ELF does not distinguish f32 and i32. Check the source prototypes as well.
    for name, (sig, threads) in ABI.items():
        m = re.search(
            r"KERNEL\s+__launch_bounds__\((\d+)(?:,\s*\d+)?\)\s+void\s+" + name + r"\s*\(([^)]*)\)", source
        )
        check(m is not None, "missing definition " + name)
        kinds = "".join("P" if "*" in arg else "f" if "float" in arg else "i" for arg in m[2].split(","))
        check((kinds, int(m[1])) == (sig, threads), (name, sig, kinds, threads, m[1]))


def build(*, rebuild=False):
    require_sdk()
    check_prototypes()
    key = build_id()
    path = CACHE / (key + ".hsaco")
    if rebuild or not path.is_file():
        compile_object(SRC, path, PORT_P3_SHA)
    check(build_id() == key, "changed during compilation")
    audit = inspect_object(path, ABI, WMMA)
    check(audit["sha256"] == PORT_P3_SHA, "changed Pass 3 binary")
    audit.update(source_sha256=sha(SRC.read_bytes()), flags=[flag.replace(str(SDK), "<SDK>") for flag in FLAGS],
                 compiler_unit=CUID[SRC.name], sdk="7.2.1", key=key)
    dump(path.with_suffix(".json"), audit)
    return audit


def qualified_path():
    key = build_id()
    path = CACHE / (key + ".hsaco")
    check(path.is_file() and path.with_suffix(".json").is_file(),
          "Missing Pass 3 object or ABI report. Run qualify_pass3.py --cpu-only --rebuild, then hardware qualification.")
    report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    check(report["key"] == key and sha(path.read_bytes()) == report["sha256"] == PORT_P3_SHA
          and report["source_sha256"] == sha(SRC.read_bytes()), "changed P3 object")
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
    parser.add_argument("--rebuild", action="store_true", help="Recompile and verify both objects offline")
    args = parser.parse_args()
    base = baseline(rebuild=args.rebuild)
    dump(WORK / "baseline.json", base)
    print(
        "Pass 2",
        len(base["object"]["symbols"]),
        "verified kernels,",
        len(base["matched_dream_sources"]),
        "matched v11 sources",
    )
    if args.build or args.rebuild:
        result = build(rebuild=args.rebuild)
        print(result["key"])
        for name, spec in result["symbols"].items():
            print(name, "VGPR", spec["vgpr"], "LDS", spec["lds"], "WMMA", spec["wmma"])
