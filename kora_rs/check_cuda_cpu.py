"""Static CUDA/FFI audit and single-worker execution of the CUDA sources on CPU.
The nvcc-linked binary is inspected as bytes and is NEVER executed by this module.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

ROOT = Path(__file__).resolve().parent
EXE = "kora-rs.exe" if os.name == "nt" else "kora-rs"
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve()
SIM = TARGET / "sim/release" / EXE


def check(ok, msg):
    if not ok:
        raise AssertionError(msg)


def arguments(code, start):
    args, left, depth = [], start, 1
    for i in range(start, len(code)):
        if code[i] == "(":
            depth += 1
        elif code[i] == ")":
            depth -= 1
            if depth == 0:
                if code[left:i].strip():
                    args.append(code[left:i].strip())
                return args
        elif code[i] == "," and depth == 1:
            args.append(code[left:i].strip())
            left = i + 1
    raise AssertionError("unbalanced native signature")


def static_audit():
    kernel = (ROOT / "cuda/kora_kernels.cuh").read_text(encoding="utf8")
    host = (ROOT / "cuda/kora_cuda.cu").read_text(encoding="utf8")
    ffi = (ROOT / "src/cuda.rs").read_text(encoding="utf8")
    abi = (ROOT / "cuda/kora_abi.h").read_text(encoding="utf8")
    defs = {m[1]: len(arguments(kernel, m.end())) for m in re.finditer(r"GLOBAL void (\w+)\(", kernel)}
    sites = {}
    for m in re.finditer(r"^\s+RUN\(", host, re.M):
        args = arguments(host, m.end())
        name = args[0]
        check(name in defs and defs[name] == len(args) - 3, f"launch signature: {name}")
        check(args[2] in ("1", "THREADS"), "unchecked block size")
        sites[name] = sites.get(name, 0) + 1
    check(set(defs) == set(sites), f"unlaunched kernels: {set(defs) - set(sites)}")
    check(
        {
            "rmsnorm",
            "rope",
            "gqa_decode_attn",
            "swiglu",
            "static_engram",
            "shared_sem_bank",
            "copydoc_pointer",
            "depth_route",
            "mtp_draft",
            "finish_pair",
        }
        <= set(defs),
        "missing model kernels",
    )
    exports = {}
    for m in re.finditer(r"(kr_\w+)\(", abi):
        name = m[1]
        arity = len(arguments(abi, m.end()))
        rust = re.search(r"fn " + name + r"\(", ffi)
        native = re.search(r'extern "C" [^\n]*? ' + name + r"\(", host)
        check(
            rust
            and native
            and arity == len(arguments(ffi, rust.end())) == len(arguments(host, native.end())),
            f"C ABI arity {name}",
        )
        exports[name] = arity
    check(
        set(exports) == {
            "kr_error", "kr_create", "kr_upload", "kr_fences", "kr_generate", "kr_destroy",
            "kr_stream_start", "kr_stream_step",
        },
        "FFI",
    )
    step = host[host.index("    void decode()") : host.index("    void capture()")]
    check(
        all(k not in step for k in ("download(", "upload(", "sync()", "cudaMemcpy", "cudaMalloc")),
        "decode host transfer",
    )
    check(
        "cudaGraphLaunch" in host and "cudaStreamBeginCapture" in host and "cudaGraphInstantiate" in host,
        "graph path",
    )
    check("size_t)layer" in kernel and "kv_index" in kernel, "cache offset width")
    # Inclusive final element of each K, V and CopyDoc row, across every legal B.
    max_kv = 0
    for batch in range(1, 65):
        for layers, context, heads, kv, d in [
            (6, 96, 6, 2, 96),
            (16, 2048, 12, 4, 768),
            (64, 4096, 32, 32, 4096),
        ]:
            width = (d // heads) * kv
            for lane in {0, batch - 1}:
                for layer in {0, layers - 1, layers}:
                    last = ((layer * batch + lane) * context + context - 1) * (2 * width) + 2 * width - 1
                    limit = (layers + 1) * batch * context * 2 * width
                    check(0 <= last < limit, "KV overflow")
                    if layer == layers and lane == batch - 1:
                        check(last + 1 == limit, "last draft element")
                    for head in range(heads):
                        offset = head // (heads // kv) * (d // heads)
                        check(offset + d // heads <= width, "GQA mapping")
                    check((lane * context + context - 1) * 128 + 127 < batch * context * 128, "pointer")
                    check(2 * batch <= 128, "verifier tile")
                    max_kv = max(max_kv, last)
    return dict(
        kernel_arity=defs,
        launch_sites=sites,
        ffi_arity=exports,
        indexed_batches=64,
        largest_tested_element=max_kv,
        graph_present=True,
        decode_transfers=0,
        abi_sizes_checked_by_both_compilers=True,
    )


def build(run, cuda_home=None, require_nvcc=False):
    audit = static_audit()
    base = ["--release", "--locked", "--features", "cuda-sim", "--target-dir", TARGET / "sim"]
    run(["cargo", "build", *base])
    tests = run(["cargo", "test", *base])
    audit["sim_tests"] = [s for s in tests.stdout.splitlines() if s.startswith("test result:")]
    local = TARGET / "cuda-toolchain"
    found = shutil.which("nvcc")
    home = Path(
        cuda_home
        or os.environ.get("CUDA_HOME")
        or os.environ.get("CUDA_PATH")
        or (local if local.exists() else (Path(found).parent.parent if found else "/usr/local/cuda"))
    )
    nvcc = home / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
    audit.update(
        gpu_executed=False,
        simulation="CPU, one logical worker per block, scalar GEMM",
        device_runtime_tested=False,
        nvcc_compiled=False,
    )
    if nvcc.is_file():
        env = dict(
            CUDA_HOME=str(home.resolve()),
            CUDA_PATH=str(home.resolve()),
            NVCC=str(nvcc.resolve()),
            PATH=str(home.resolve() / "bin") + os.pathsep + os.environ.get("PATH", ""),
        )
        audit["compiler"] = run([nvcc, "--version"], env=env).stdout.strip().splitlines()[-2]
        codes = set(run([nvcc, "--list-gpu-code"], env=env).stdout.split())
        audit["builds"] = []
        for sm in ("80", "120"):
            if f"sm_{sm}" not in codes:
                continue
            t0 = time.monotonic()
            # An explicit target keeps compilation independent of any GPU probe.
            dst = TARGET / ("nvcc" if sm == "80" else f"nvcc-{sm}")
            run(["cargo", "build", "--release", "--locked", "--features", "cuda", "--target-dir", dst],
                env={**env, "KORA_CUDA_ARCH": sm})
            seconds = time.monotonic() - t0
            exe = (dst / "release" / EXE).read_bytes()
            symbols = [k for k in audit["kernel_arity"] if k.encode() in exe]
            check(len(symbols) == len(audit["kernel_arity"]), "missing compiled CUDA kernel names")
            check(b"cublas" in exe and b"cudart" in exe, "CUDA linkage")
            audit["builds"].append(dict(
                target=f"sm_{sm} + compute_{sm} PTX",
                linked_kernel_names=symbols,
                cuda_binary_sha256=hashlib.sha256(exe).hexdigest(),
                incremental_build_s=seconds,
            ))
        check(audit["builds"], "nvcc supports neither SM 80 nor SM 120")
        audit.update(nvcc_compiled=True, **audit["builds"][0])
    elif require_nvcc:
        raise RuntimeError("nvcc is required by --require-nvcc")
    return audit


def verify_sim(run, path, home):
    result = run([SIM, "verify", "--model", path, "--device", "cuda-sim", "--ref", home / "ref.json"])
    return json.loads(result.stdout)


def compare_batches(run, binary, path, home, natural, regular):
    # B=64 consumes all 128 verifier slots. Row 128 deliberately straddles a
    # prefill tile. Some lanes end immediately, others commit 1 or 2 tokens.
    prompts = [
        natural,
        regular,
        [0],
        [20, 15, 13, 15, 13, 0, 3, 80, 80, 80, 80, 5, 4],
        [0] + [10, 11, 12, 13] * 20 + [0, 27, 24],
    ]
    rows = []
    for i in range(64):
        prefix = prompts[i % len(prompts)]
        rows.append(dict(id=i, ids=prefix, max_tokens=8 if i else 12, stops=[111] if i == 5 else []))
    inp = home / "lanes.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")

    def get(exe, device, spec, bayes, batch):
        out = home / "lanes-out.jsonl"
        opt = (["--spec"] if spec else []) + (["--bayes-guard"] if bayes else [])
        run(
            [
                exe,
                "batch-gen",
                "--model",
                path,
                "--device",
                device,
                "--in",
                inp,
                "--out",
                out,
                "--batch",
                batch,
                "--max-user-copy-run",
                3,
                *opt,
            ]
        )
        return [json.loads(s) for s in out.read_text(encoding="utf8").splitlines()]

    checks = []
    for spec, bayes, batch in [(False, False, 64), (True, False, 64), (True, True, 7)]:
        actual = get(SIM, "cuda-sim", spec, bayes, batch)
        expected = get(binary, "cpu", spec, bayes, batch)
        check(actual == expected, f"simulation/CPU mismatch B={batch} spec={spec} bayes={bayes}")
        accepted = sum(x["stats"]["accepted"] for x in actual)
        offered = sum(x["stats"]["offered"] for x in actual)
        if spec and not bayes:
            check(0 < accepted < offered, "simulation must cover acceptance and rejection")
        checks.append(
            dict(
                batch=batch,
                exact=True,
                requests=len(actual),
                spec=spec,
                bayes=bayes,
                accepted=accepted,
                offered=offered,
            )
        )
    return checks


def sanitizer(run):
    dst = TARGET / "asan"
    dst.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        root = os.environ.get("ProgramFiles(x86)") or os.environ.get("ProgramFiles")
        if not root:
            return dict(ran=False, reason="no Program Files directory")
        install = Path(root) / "Microsoft Visual Studio/Installer"
        if not (install / "vswhere.exe").exists():
            return dict(ran=False, reason="no Visual Studio locator")
        base = run(
            [
                install / "vswhere.exe",
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ]
        ).stdout.strip()
        vcvars = Path(base) / "VC/Auxiliary/Build/vcvars64.bat"
        if not vcvars.exists() or not list(
            Path(base).glob("VC/Tools/MSVC/*/bin/Hostx64/x64/clang_rt.asan_dynamic-x86_64.dll")
        ):
            return dict(ran=False, reason="MSVC AddressSanitizer unavailable")
        # A local env wrapper keeps the required runtime DLL on this process' PATH.
        script = dst / "check.cmd"
        script.write_text(
            '@echo off\ncall "%KR_VCVARS%" >nul || exit /b 1\n'
            "cl.exe /nologo /std:c++17 /O2 /MD /EHsc /Z7 /fsanitize=address "
            '/Fo"%~dp0audit.obj" /Fe"%~dp0audit.exe" tests\\asan_cpu.cpp '
            '/link /DEBUG /PDB:"%~dp0audit.pdb" || exit /b 1\n'
            '"%~dp0audit.exe"\n',
            encoding="ascii",
        )
        p = run(
            [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", script],
            env=dict(KR_VCVARS=str(vcvars), PATH=str(install) + os.pathsep + os.environ.get("PATH", "")),
        )
        tool = "MSVC AddressSanitizer"
    else:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            return dict(ran=False, reason="no C++ compiler")
        run(
            [
                compiler,
                "-std=c++17",
                "-O1",
                "-g",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "tests/asan_cpu.cpp",
                "-o",
                dst / "audit",
            ]
        )
        p = run([dst / "audit"], env=dict(UBSAN_OPTIONS="halt_on_error=1"))
        tool = "AddressSanitizer and UndefinedBehaviorSanitizer"
    check("ASAN CPU checks 444" in p.stdout, "sanitizer harness did not finish")
    check("ASAN stream checks 28" in p.stdout, "streaming sanitizer harness did not finish")
    return dict(ran=True, tool=tool, request_checks=444, streaming_checks=28, device="cpu", errors=0)
