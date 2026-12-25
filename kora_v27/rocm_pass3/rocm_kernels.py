"""Build a local AMD code object and launch on the active PyTorch HIP stream.

No Python extension ABI, system-wide installation, or external package lookup
is needed. Kernel sources are compiled from the adjacent .hip file only.
"""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
SDK = Path(sys.prefix) / "Lib" / "site-packages" / "_rocm_sdk_core"
SOURCE = HERE / "rocm_ops.hip"

# Checked against the explicit (non-hidden) AMDGPU kernel metadata. Fail on
# an ABI mismatch before hipModuleLaunchKernel can dereference a short list.
SOURCE_SHA256 = "078e2856c9bb64ae77ce4013049a9a09aa883c70e25760eb0ccfe66c7b662b75"
QUALIFIED_OBJECT = "85aa48d73093524dd7ce12c32e33b6f0ef83bd42d980822d851dc653993231bc.hsaco"
OBJECT_SHA256 = "33efc9b6f07fbf3854953f235d1e628f39c119d4236b83f4f9b030254aeda440"
ABI = {
    "canon": ("PPPPi", 256),
    "canon_grad": ("PPPPPPii", 256),
    "hc_read": ("PPP", 256),
    "hc_read_grad": ("PPPPP", 256),
    "hc_write": ("PPPPPPi", 256),
    "hc_write_grad": ("PPPPPPPPPPPi", 256),
    "vocab_loss": ("PPPPPPf", 256),
    "vocab_grad": ("PPPPPPf", 256),
    "vocab_loss8": ("PPPPPPf", 256),
    "vocab_grad8": ("PPPPPPf", 256),
    "reduce_expert": ("PPPi", 256),
    "pack_input": ("PPP", 256),
    "pack_grad": ("PPP", 256),
    "rope_pairs": ("PPPPiiii", 256),
    "route1": ("PPPPPPP", 256),
    "route_grad1": ("PPPPPPPPPP", 256),
    "route_strip1": ("PPPPPPPPPPi", 256),
    "route2": ("PPPPPPP", 256),
    "route_grad2": ("PPPPPPPPPP", 256),
    "route_strip2": ("PPPPPPPPPPi", 256),
    "route3": ("PPPPPPP", 256),
    "route_grad3": ("PPPPPPPPPP", 256),
    "route_strip3": ("PPPPPPPPPPi", 256),
    "route4": ("PPPPPPP", 256),
    "route_grad4": ("PPPPPPPPPP", 256),
    "route_strip4": ("PPPPPPPPPPi", 256),
    "polar_axpby": ("PPPPPii", 256),
    "polar_scale": ("PPPii", 256),
    "polar_axpby8": ("PPPPPii", 256),
    "polar_scale8": ("PPPi", 256),
    "witness": ("PPPPPPPPPPi", 256),
    "witness_grad": ("PPPPPPPPPPi", 256),
    "hc_project": ("PPPPPP", 256),
    "hc_project_grad": ("PPPPPPPP", 256),
    "mu_momentum": ("PP", 256),
    "mu_reduce": ("PPi", 256),
    "mu_pack": ("PPP", 256),
    "mu_square_norm": ("PPi", 256),
    "mu_coeff": ("PPPiii", 256),
    "mu_rows": ("PPPPii", 256),
    "mu_ratio": ("PPPPi", 256),
    "mu_apply": ("PPPPii", 256),
    "hc_start2": ("PPPPPPPPiiiPi", 256),
    "hc_start2_grad": ("PPPPPPPPPPPPPiiiPPi", 256),
    "hc_middle2": ("PPPPPPPPiiiPi", 256),
    "hc_middle2_grad": ("PPPPPPPPPPPPPiiiPPi", 256),
    "hc_finish": ("PPi", 256),
    "moe_count": ("PPPii", 256),
    "moe_scan": ("PPPPPiii", 256),
    "moe_place": ("PPPPPPii", 256),
    "moe_pack8": ("PPPP", 256),
    "moe_unsort": ("PPPii", 256),
    "moe_merge": ("PPPi", 256),
    "wmma_layout": ("PPP", 32),
    "moe_up": ("PPPPP", 128),
    "moe_down": ("PPPPP", 128),
    "moe_ddown": ("PPPPP", 128),
    "moe_dup": ("PPPPP", 128),
    "moe_wup": ("PPPP", 128),
    "moe_wdown": ("PPPP", 128),
    "polar_syrk": ("PPi", 128),
    "hc_combine": ("PPPPPPPPPPii", 256),
    "hc_combine_grad": ("PPPPPPPPPPPPPii", 256),
    "hc_exit": ("PPPPPPPPPPii", 256),
    "hc_exit_grad": ("PPPPPPPPPPPPPii", 256),
    "qkv_post": ("PPPPPPPPPPPiii", 256),
    "qkv_backward": ("PPPPPPPPPPPPPPPiii", 256),
    "qkv_finish": ("PPPPPPii", 256),
    "canon_window": ("PPPPiii", 128),
    "canon_window_grad": ("PPPPPPiii", 128),
}


def compile_local():
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx1100" or not torch.version.hip:
        raise RuntimeError(f"Unqualified GPU for the native HIP kernels: {arch}")
    flags = ["--genco", "--offload-arch=gfx1100", "-std=c++17", "-O3", "-ffp-contract=off",
             f"--rocm-path={SDK}", f"--rocm-device-lib-path={SDK / 'lib/llvm/amdgcn/bitcode'}",
             f"-I{SDK / 'include'}"]
    source = SOURCE.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("The HIP source and validated launcher ABI differ. Refusing to load or build.")
    digest = hashlib.sha256(source + repr((flags, torch.version.hip)).encode()).hexdigest()
    directory = HERE / ".hip_cache"
    directory.mkdir(exist_ok=True)
    target = directory / (digest + ".hsaco")
    if target.is_file():
        if target.name == QUALIFIED_OBJECT and hashlib.sha256(target.read_bytes()).hexdigest() != OBJECT_SHA256:
            raise RuntimeError("The cached gfx1100 object changed. Refusing to load it.")
        return target
    if os.environ.get("KORA_CACHE_ONLY") == "1":
        raise RuntimeError("Missing qualified code object in cache-only mode")
    with tempfile.TemporaryDirectory(dir=directory) as work:
        obj = Path(work) / "ops.hsaco"
        result = subprocess.run([SDK / "bin/hipcc.exe", *flags, SOURCE, "-o", obj], cwd=HERE,
                                env=dict(os.environ, HIP_PATH=str(SDK), ROCM_PATH=str(SDK), TEMP=work, TMP=work),
                                capture_output=True, timeout=180, creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode or not obj.is_file():
            raise RuntimeError((result.stdout + result.stderr).decode("utf-8", "replace")[:2000])
        if SOURCE.read_bytes() != source:
            raise RuntimeError("The HIP source changed during compilation")
        # No worker ever overwrites a live code object on Windows.
        try:
            obj.rename(target)
        except FileExistsError:
            if target.read_bytes() != obj.read_bytes():
                raise RuntimeError("Inconsistent concurrent HIP builds")
    return target


class Module:
    def __init__(self, path):
        torch.cuda.init()
        self.api = ct.WinDLL(str(SDK / "bin/amdhip64_7.dll"))
        self.api.hipGetErrorString.restype = ct.c_char_p
        self.api.hipGetErrorString.argtypes = [ct.c_int]
        self.module = ct.c_void_p()
        self.check(self.api.hipModuleLoad(ct.byref(self.module), os.fsencode(path)))
        self.symbols = {}
        self.guard = None

    def check(self, code):
        if code:
            raise RuntimeError(f"HIP error {code}: {self.api.hipGetErrorString(code)!r}")

    def launch(self, name, grid, *args, threads=256):
        signature, expected = ABI[name]
        dims = (grid, 1, 1) if isinstance(grid, int) else grid
        if (len(args) != len(signature) or threads != expected or len(dims) != 3
                or min(dims) < 1 or max(dims[1:]) > 65535):
            raise ValueError(f"{name}: invalid launch {dims}/{threads} with {len(args)} arguments")
        if self.guard is not None:
            self.guard.before(name, dims, threads, args)
        fn = self.symbols.get(name)
        if fn is None:
            fn = ct.c_void_p()
            self.check(self.api.hipModuleGetFunction(ct.byref(fn), self.module, name.encode()))
            self.symbols[name] = fn
        values = []
        for kind, v in zip(signature, args, strict=True):
            if kind == "P" and isinstance(v, torch.Tensor) and v.is_cuda:
                values.append(ct.c_void_p(v.data_ptr()))
            elif kind == "f" and isinstance(v, float):
                values.append(ct.c_float(v))
            elif kind == "i" and isinstance(v, int):
                values.append(ct.c_int(v))
            else:
                raise TypeError(f"{name}: expected {kind}, got {type(v).__name__}")
        params = (ct.c_void_p * len(values))(*(ct.addressof(i) for i in values))
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.api.hipModuleLaunchKernel(fn, *dims, threads, 1, 1, 0, stream, params, None))
        if self.guard is not None:
            self.guard.after(name, dims, threads, args)


@lru_cache(maxsize=1)
def module():
    return Module(compile_local())
