"""Exact final fields and hardened, deterministic one-shot Python test execution."""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
NUMBER = re.compile(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE]([+-]?\d{1,3}))?", re.ASCII)
LABEL = re.compile(r"(?i)(?:####|(?:final\s+)?answer\s*(?:is\b|[:=]))")
RELAXED = re.compile(r"(?i)^(?:(?:so|therefore|thus|hence)[, ]+\s*)?(?:the\s+)?"
                     r"(?:(?:final\s+)?(?:answer|result)\s*(?:is\b|[:=])\s*)(.+)$")
UNIT = re.compile(r"(?i)\s+(?:dollars?|cents?|USD|hours?|minutes?|seconds?|days?|years?|"
                  r"miles?|meters?|kilometers?|items?|points?|books?|people|apples?|kg|cm|km|lbs?)$")
FENCE = chr(96) * 3


def visible(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 65536:
        return ""
    text = text.strip()
    if "<think>" in text or "</think>" in text:
        if (not text.startswith("<think>") or text.count("<think>") != 1
                or text.count("</think>") != 1):
            return ""
        text = text.split("</think>", 1)[1].strip()
    return text


def braced(s, start):
    if start >= len(s) or s[start] != "{":
        raise ValueError("Missing brace")
    level = 1
    for i in range(start + 1, len(s)):
        level += (s[i] == "{") - (s[i] == "}")
        if level > 12:
            raise ValueError("Excessive nesting")
        if not level:
            return s[start + 1:i], i + 1
    raise ValueError("Unbalanced braces")


def strip_wrappers(field):
    field = field.strip().replace("\u2212", "-").replace(r"\,", "").replace("{,}", ",")
    for left, right in ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")):
        if field.startswith(left) and field.endswith(right) and len(field) > len(left) + len(right):
            field = field[len(left):-len(right)].strip()
    return field


def canonical(field, *, symbolic=False, depth=0):
    """Only parse a bounded grammar. Never feed untrusted strings to eval or sympify."""
    if not isinstance(field, str) or len(field) > 256 or depth > 8:
        raise ValueError("Invalid answer size")
    s = strip_wrappers(field).replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    if s.endswith("%"):
        return canonical(s[:-1].removesuffix("\\"), symbolic=symbolic, depth=depth + 1) / 100
    match = NUMBER.fullmatch(s)
    if match:
        if len(s) > 100 or abs(int(match[1] or "0")) > 100:
            raise ValueError("Numeric range exceeded")
        return Fraction(s.replace(",", ""))
    sign = -1 if s.startswith("-") else 1
    if s.startswith(("-", "+")):
        s = s[1:].lstrip()
    if s.startswith(("+", "-")):
        raise ValueError("Repeated sign")

    def sub(field):
        return canonical(field, symbolic=symbolic, depth=depth + 1)

    if s.startswith(r"\frac"):
        a, end = braced(s, 5)
        b, last = braced(s, end)
        if last != len(s):
            raise ValueError("Extra fraction suffix")
        num, den = sub(a), sub(b)
    elif s.count("/") == 1:
        a, b = s.split("/")
        num, den = sub(a), sub(b)
    elif s.startswith(r"\sqrt"):
        body, end = braced(s, 5)
        value = sub(body)
        if end != len(s) or not isinstance(value, Fraction) or value < 0:
            raise ValueError("Invalid square root")
        a, b = math.isqrt(value.numerator), math.isqrt(value.denominator)
        if (a * a, b * b) == (value.numerator, value.denominator):
            return sign * Fraction(a, b)
        if not symbolic:
            raise ValueError("Irrational square root requires symbolic mode")
        import sympy
        return sign * sympy.sqrt(sympy.Rational(value.numerator, value.denominator))
    elif symbolic and s.endswith(r"\pi"):
        import sympy
        return sign * sub(s[:-3].removesuffix("*") or "1") * sympy.pi
    else:
        raise ValueError("Unsupported numeric syntax")
    if den == 0:
        raise ValueError("Zero denominator")
    return sign * num / den


def extract_answer(text, *, relaxed=False):
    """A single terminal boxed or explicit answer, or a wholly numeric response."""
    s = visible(text)
    if not s:
        return None
    markers = list(LABEL.finditer(s))
    if len(markers) > 1:
        return None
    if r"\boxed" in s:
        if s.count(r"\boxed") != 1:
            return None
        before, box = s.split(r"\boxed", 1)
        if markers and before[markers[0].end():].strip().strip("$").strip() not in ("", r"\[", r"\("):
            return None
        try:
            box = box.lstrip()
            body, end = braced(box, 0)
        except ValueError:
            return None
        tail = box[end:].strip().rstrip(".!").strip()
        if tail not in ("", "$", "$$", r"\]", r"\)"):
            return None
        return body.strip()
    line = s.splitlines()[-1].strip()
    strict = re.fullmatch(r"(?i)(?:####|final\s+answer\s*(?:is\b|[:=]))\s*(.+)", line)
    if strict:
        field = strict[1]
    elif relaxed and (match := RELAXED.fullmatch(line)):
        field = match[1]
    elif "\n" not in s and not markers:
        field = s
    else:
        return None
    field = field.strip().removesuffix("!").removesuffix(".").strip()
    if relaxed:
        field = UNIT.sub("", field).strip()
        if field.startswith("$") and not field.endswith("$"):
            field = field[1:].strip()
    return field or None


def parsed_answer(text, *, relaxed=False, symbolic=False):
    try:
        return canonical(extract_answer(text, relaxed=relaxed), symbolic=symbolic)
    except (ValueError, ArithmeticError, TypeError, RecursionError):
        return None


@dataclass(frozen=True)
class MathResult:
    strict_format: bool
    relaxed_extract: bool
    format_ok: bool


def reference_answer(expected, *, symbolic=False):
    """Use the designated GSM8K gold field even if the explanation mentions an answer."""
    text = str(expected)
    if text.count("####") == 1:
        text = text.split("####", 1)[1].strip()
        if not text or "\n" in text:
            return None
    return parsed_answer(text, relaxed=True, symbolic=symbolic)


def verify_math(text, expected, *, symbolic=False):
    gold = reference_answer(expected, symbolic=symbolic)
    if gold is None:
        raise ValueError("Unverifiable gold answer")
    strict = parsed_answer(text, symbolic=symbolic)
    relaxed = parsed_answer(text, relaxed=True, symbolic=symbolic)
    return MathResult(bool(strict == gold), bool(relaxed == gold), strict is not None)


def code_answer(text):
    s = visible(text)
    if FENCE in s:
        if s.count(FENCE) != 2:
            return ""
        before, body, after = s.split(FENCE)
        if after.strip():
            return ""
        s = re.sub(r"(?i)^(?:python3?|py)?[ \t]*\r?\n", "", body)
    return s.strip()


@dataclass(frozen=True)
class CodeResult:
    passed: bool
    reason: str
    tests_passed: int
    tests_total: int
    backend: str
    reaped: bool
    pids: tuple

    @property
    def format_ok(self):
        return self.reason not in ("syntax", "rejected", "empty", "setup")


def _windows_job(process):
    from ctypes import wintypes as w
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    size = ctypes.c_size_t

    class Limits(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                    ("flags", w.DWORD), ("min_working_set", size), ("max_working_set", size),
                    ("active", w.DWORD), ("affinity", size), ("priority", w.DWORD),
                    ("scheduling", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Limits), ("io", ctypes.c_uint64 * 6),
                    ("process_memory", size), ("job_memory", size),
                    ("peak_process", size), ("peak_job", size)]

    create = kernel.CreateJobObjectW
    create.argtypes, create.restype = (ctypes.c_void_p, w.LPCWSTR), w.HANDLE
    set_info = kernel.SetInformationJobObject
    set_info.argtypes, set_info.restype = (w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD), w.BOOL
    assign = kernel.AssignProcessToJobObject
    assign.argtypes, assign.restype = (w.HANDLE, w.HANDLE), w.BOOL
    close = kernel.CloseHandle
    close.argtypes, close.restype = (w.HANDLE,), w.BOOL
    handle = create(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = Extended()
    limits.basic.flags = 0x2000 | 0x100 | 0x8  # Kill-on-close, process memory, active process.
    limits.basic.active = 1
    limits.process_memory = 384 << 20
    if (not set_info(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            or not assign(handle, w.HANDLE(int(process._handle)))):
        error = ctypes.get_last_error()
        close(handle)
        raise ctypes.WinError(error)

    def release():
        if not close(handle):
            raise ctypes.WinError(ctypes.get_last_error())

    return release


def _one(payload, directory, deadline):
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
    env.update(PYTHONHASHSEED="0", PYTHONUTF8="1", TEMP=directory, TMP=directory, TMPDIR=directory,
               HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    # Use the actual interpreter. A Windows venv redirector would create a second process.
    executable = getattr(sys, "_base_executable", sys.executable)
    command = [executable, "-B", "-P", "-s", "-S", str(HERE / "_sandbox_worker.py")]
    proc = subprocess.Popen(command, cwd=directory, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, close_fds=True, start_new_session=os.name != "nt",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    release = None
    timeout = False
    output = b""
    try:
        if os.name == "nt":
            release = _windows_job(proc)
        output, _ = proc.communicate(payload, timeout=max(.0001, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        timeout = True
    finally:
        if os.name == "nt":
            import _winapi
            if release is not None:
                release()
            else:
                proc.kill()
            # Closing the job can publish an exit code before kernel teardown.
            # Wait on the original handle even if Popen already cached a code.
            if _winapi.WaitForSingleObject(proc._handle, 5000) != _winapi.WAIT_OBJECT_0:
                proc.kill()
                if _winapi.WaitForSingleObject(proc._handle, 5000) != _winapi.WAIT_OBJECT_0:
                    raise RuntimeError("Could not confirm worker termination")
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait()
        if timeout:
            proc.communicate()
        for pipe in (proc.stdin, proc.stdout):
            if pipe and not pipe.closed:
                pipe.close()
    if timeout or time.monotonic() > deadline:
        reason = "timeout"
    elif proc.returncode == 0 and output == b"VERIFIED\n":
        reason = "passed"
    else:
        reason = {10: "assertion", 11: "syntax", 12: "rejected", 13: "runtime", 14: "empty",
                  15: "setup"}.get(proc.returncode, "worker_error")
    return reason, proc.pid, proc.returncode is not None


def verify_python(solution, tests, *, entry=None, per_test=2.5, total=8., temp_root=None):
    """Run each independent test in a disposable process and wait for every exit."""
    backend = "windows-job" if os.name == "nt" else "linux-seccomp"
    if sys.platform != "win32" and not sys.platform.startswith("linux"):
        raise RuntimeError("No supported containment backend")
    if not (0 < per_test <= 30 and 0 < total <= 300):
        raise ValueError("Invalid wall-clock limits")
    if isinstance(tests, str):
        tests = [tests]
    if (not isinstance(tests, (list, tuple)) or not tests or len(tests) > 256
            or any(not isinstance(test, str) or not test.strip() or len(test) > 65000 for test in tests)):
        raise ValueError("Require one or more bounded test programs")
    if entry is not None and (not entry.isidentifier() or entry.startswith("_")):
        raise ValueError("Invalid task entry point")
    if not isinstance(solution, str) or not solution.strip() or len(solution) > 32768:
        return CodeResult(False, "empty", 0, len(tests), backend, True, ())
    deadline = time.monotonic() + total
    done, pids, reaped = 0, [], True
    reason = "timeout"
    for test in tests:
        if time.monotonic() >= deadline:
            reason = "timeout"
            break
        payload = json.dumps(dict(solution=solution, test=test, entry=entry)).encode()
        with tempfile.TemporaryDirectory(prefix="verify-", dir=temp_root or HERE) as directory:
            reason, pid, clean = _one(payload, directory, min(deadline, time.monotonic() + per_test))
        pids.append(pid)
        reaped &= clean
        if reason == "setup":
            raise RuntimeError("Sandbox unavailable. Check Job Object permissions or libseccomp.so.2")
        if reason != "passed":
            break
        done += 1
    return CodeResult(done == len(tests) and reaped, reason, done, len(tests), backend, reaped, tuple(pids))


def decontam_check(training, heldout):
    from dataset_manifest import decontam_check as check
    return check(training, heldout)
