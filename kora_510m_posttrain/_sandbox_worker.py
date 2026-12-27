"""One-shot restricted Python worker. Invoked only by verifier_sandbox."""

from __future__ import annotations

import __future__
import array
import ast
import bisect
import builtins
import calendar
import cmath
import collections
import copy
import ctypes
import datetime
import decimal
import errno
import fractions
import functools
import hashlib
import heapq
import itertools
import json
import math
import operator
import os
import random
import re
import statistics
import string
import sys
import types
import typing

OK, FAIL, SYNTAX, DENIED, RUNTIME, EMPTY, SETUP = 0, 10, 11, 12, 13, 14, 15

SAFE_BUILTINS = (
    "abs all any ascii bin bool bytearray bytes callable chr complex dict divmod enumerate filter "
    "float format frozenset hash hex int isinstance issubclass iter len list map max min next object "
    "oct ord pow range repr reversed round set slice sorted str sum tuple zip __build_class__ "
    "Exception ArithmeticError AssertionError IndexError KeyError LookupError MemoryError NameError "
    "OverflowError RecursionError RuntimeError StopIteration SystemExit TypeError ValueError "
    "ZeroDivisionError NotImplementedError"
).split()
MODULES = {}


def expose(module, names):
    permitted = {name: getattr(module, name) for name in names.split() if hasattr(module, name)}
    MODULES[module.__name__] = types.SimpleNamespace(**permitted)


expose(math, " ".join(n for n in dir(math) if not n.startswith("_")))
expose(cmath, " ".join(n for n in dir(cmath) if not n.startswith("_")))
expose(itertools, " ".join(n for n in dir(itertools) if not n.startswith("_")))
expose(bisect, "bisect bisect_left bisect_right insort insort_left insort_right")
expose(heapq, "heapify heappop heappush heappushpop heapreplace merge nlargest nsmallest")
expose(collections, "Counter defaultdict deque OrderedDict ChainMap")
expose(functools, "reduce partial lru_cache cache cmp_to_key")
expose(operator,
       "add sub mul truediv floordiv mod pow neg pos abs eq ne lt le gt ge and_ or_ xor invert "
       "not_ truth is_ is_not concat contains countOf indexOf getitem itemgetter")
expose(array, "array")
expose(datetime, "date time datetime timedelta timezone")
expose(calendar, "isleap leapdays weekday monthrange monthcalendar month_name day_name day_abbr month_abbr")
expose(copy, "copy deepcopy")
expose(decimal, "Decimal ROUND_HALF_UP ROUND_HALF_EVEN")
expose(fractions, "Fraction")
expose(typing, "Any List Dict Tuple Union Optional Set Iterable Sequence Callable DefaultDict")
expose(string, "ascii_letters ascii_lowercase ascii_uppercase digits punctuation whitespace hexdigits")
expose(re, "search match fullmatch findall finditer sub split escape compile IGNORECASE MULTILINE DOTALL I M S")
expose(statistics, "mean fmean median mode stdev pstdev variance pvariance multimode")
expose(hashlib, "md5 sha1 sha256 sha512")
expose(random, "Random random randint randrange sample choice choices shuffle uniform seed")


def _safe_setrecursionlimit(limit):
    if not isinstance(limit, int) or not 100 <= limit <= 5000:
        raise PermissionError
    sys.setrecursionlimit(limit)


MODULES["sys"] = types.SimpleNamespace(
    maxsize=sys.maxsize,
    float_info=sys.float_info,
    int_info=sys.int_info,
    maxunicode=sys.maxunicode,
    setrecursionlimit=_safe_setrecursionlimit,
)


def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in MODULES:
        raise PermissionError
    return MODULES[name]


def _safe_type(obj):
    return type(obj)


def _safe_hasattr(obj, name):
    if not isinstance(name, str) or name.startswith("_") or name in DENY_ATTRS:
        raise PermissionError
    return hasattr(obj, name)


def _safe_print(*args, **kwargs):
    return None


def _safe_exit(code=0):
    raise SystemExit(code)


def environment():
    safe = {name: getattr(builtins, name) for name in SAFE_BUILTINS}
    safe["__import__"] = safe_import
    safe["type"] = _safe_type
    safe["hasattr"] = _safe_hasattr
    safe["print"] = _safe_print
    safe["exit"] = _safe_exit
    return {"__builtins__": safe, "__name__": "candidate"}


def linux_limits():
    import resource
    # Load shared libraries and build the seccomp filter before tightening FD/AS limits.
    libc = ctypes.CDLL(None, use_errno=True)
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    # Prefer SCMP_ACT_KILL_PROCESS (0x80000000); fall back to SCMP_ACT_KILL_THREAD (0x00000000)
    # on container kernels (e.g., gVisor) where KILL_PROCESS is unavailable (worker is single-threaded).
    ctx = lib.seccomp_init(0x80000000) or lib.seccomp_init(0x00000000)
    if not ctx:
        raise OSError(ctypes.get_errno(), "seccomp_init")
    for name in ("read write close exit exit_group brk mmap mremap munmap mprotect madvise futex "
                 "rt_sigreturn rt_sigaction rt_sigprocmask sigaltstack clock_gettime gettimeofday "
                 "getpid gettid getrandom sched_yield fstat lseek").split():
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and lib.seccomp_rule_add(ctx, 0x7fff0000, number, 0) != 0:
            raise OSError(ctypes.get_errno(), "seccomp_rule_add")
    # Deny path probes with EPERM instead of SIGSYS so CPython 3.12+ SyntaxError
    # formatting (which probes virtual filenames via openat) raises SyntaxError cleanly
    # while blocking every filesystem access in the kernel.
    eperm = 0x00050000 | (errno.EPERM & 0xFFFF)
    for name in ("open openat openat2 stat lstat newfstatat statx access faccessat faccessat2").split():
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and lib.seccomp_rule_add(ctx, eperm, number, 0) != 0:
            raise OSError(ctypes.get_errno(), "seccomp_rule_add")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (384 << 20, 384 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
    if libc.prctl(1, 9, 0, 0, 0) or libc.prctl(38, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "prctl")
    if lib.seccomp_load(ctx) != 0:
        raise OSError(ctypes.get_errno(), "seccomp_load")


DENY_NAMES = frozenset((
    "eval exec compile open breakpoint help dir vars globals locals super "
    "getattr setattr delattr memoryview quit copyright credits license "
    "classmethod staticmethod property importlib builtins"
).split())
DENY_ATTRS = frozenset(("format_map", "mro", "gi_frame", "cr_frame", "ag_frame",
                        "tb_frame", "f_globals", "f_builtins", "f_locals", "f_back", "gi_code",
                        "cr_code", "ag_code", "func_globals", "func_code", "send", "throw"))
SAFE_DUNDERS = frozenset((
    "__init__", "__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__",
    "__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__",
    "__pow__", "__neg__", "__pos__", "__abs__", "__len__", "__iter__", "__next__",
    "__getitem__", "__setitem__", "__contains__", "__repr__", "__str__", "__hash__", "__bool__",
))


def check_name(value, *, allow_safe_dunder=False):
    if value in DENY_NAMES:
        raise PermissionError
    if value.startswith("__") and not (allow_safe_dunder and value in SAFE_DUNDERS):
        raise PermissionError


def validate(tree):
    """AST safety validation applied to untrusted candidate solution code."""
    for i, node in enumerate(ast.walk(tree)):
        if i > 14000 or isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef,
                                          ast.With, ast.AsyncWith, ast.MatchClass)):
            raise PermissionError
        if isinstance(node, ast.ClassDef):
            check_name(node.name)
            if node.keywords or node.decorator_list:
                raise PermissionError
            for base in node.bases:
                if not isinstance(base, ast.Name):
                    raise PermissionError
                check_name(base.id)
        if isinstance(node, ast.Delete):
            if any(not isinstance(t, (ast.Subscript, ast.Name)) for t in node.targets):
                raise PermissionError
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if ".__" in node.value or "[_" in node.value:
                raise PermissionError
        if isinstance(node, ast.Name):
            check_name(node.id)
        if isinstance(node, ast.arg):
            check_name(node.arg)
        if isinstance(node, ast.FunctionDef):
            check_name(node.name, allow_safe_dunder=True)
        if isinstance(node, ast.Attribute):
            if node.attr in DENY_ATTRS:
                raise PermissionError
            if isinstance(node.ctx, ast.Load):
                if node.attr.startswith("_") and node.attr not in SAFE_DUNDERS:
                    raise PermissionError
            elif isinstance(node.ctx, ast.Store):
                if node.attr.startswith("_"):
                    raise PermissionError
            else:
                raise PermissionError
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in MODULES:
                raise PermissionError
            for alias in node.names:
                if alias.name.startswith("_") or not hasattr(MODULES[node.module], alias.name):
                    raise PermissionError
        if isinstance(node, ast.Import):
            if any(alias.name not in MODULES for alias in node.names):
                raise PermissionError
        if isinstance(node, ast.alias):
            check_name(node.asname or node.name)


class CountAssertions(ast.NodeTransformer):
    def visit_Assert(self, node):
        call = ast.Call(func=ast.Name(id="_record", ctx=ast.Load()), args=[node.test], keywords=[])
        return ast.copy_location(ast.Expr(call), node)


def audit(event, args):
    if (event in ("open", "compile", "import", "sys.settrace", "sys.setprofile", "code.__new__",
                  "function.__new__", "object.__getattr__", "object.__setattr__")
            or event.startswith(("os.", "socket.", "subprocess.", "ctypes.", "winreg.", "shutil."))):
        raise PermissionError


def run():
    # The parent configures the Windows job before releasing the stdin payload.
    payload = sys.stdin.buffer.read(200001)
    if len(payload) > 200000:
        return DENIED
    try:
        job = json.loads(payload)
        if sys.platform.startswith("linux"):
            linux_limits()
        elif os.name != "nt":
            return SETUP
    except BaseException:
        return SETUP
    try:
        solution = ast.parse(job["solution"], filename="<solution>")
        suite = ast.parse(job["test"], filename="<tests>")
        # Validate AST only on untrusted candidate solution code, not the trusted official test suite.
        validate(solution)
        suite = ast.fix_missing_locations(CountAssertions().visit(suite))
        flags = __future__.annotations.compiler_flag
        candidate = compile(solution, "<solution>", "exec", flags=flags, dont_inherit=True)
        tests = compile(suite, "<tests>", "exec", flags=flags, dont_inherit=True)
    except SyntaxError:
        return SYNTAX
    except BaseException:
        return DENIED
    try:
        random.seed(0)
        scope, harness = environment(), environment()
        seen = failed = 0

        def record(value):
            nonlocal seen, failed
            seen += 1
            if not value:
                failed += 1
                raise AssertionError

        harness["_record"] = record
        sys.addaudithook(audit)
        exec(candidate, scope)
        exported = {name: value for name, value in scope.items()
                    if ((isinstance(value, types.FunctionType) and value.__globals__ is scope)
                        or (isinstance(value, type) and getattr(value, "__module__", None) == "candidate"))
                    and not name.startswith("__")
                    and (name != "check" or not job.get("entry") or job.get("entry") == "check")}
        functions = {name: value for name, value in exported.items() if isinstance(value, types.FunctionType)}
        if not functions or (job.get("entry") and job["entry"] not in functions):
            return EMPTY
        harness.update(exported)
        exec(tests, harness)
        if failed:
            return FAIL
        if not seen:
            return EMPTY
        os.write(1, b"VERIFIED\n")
        return OK
    except AssertionError:
        return FAIL
    except PermissionError:
        return DENIED
    except BaseException:
        return RUNTIME


if __name__ == "__main__":
    os._exit(run())
