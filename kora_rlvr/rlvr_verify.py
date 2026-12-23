"""Deterministic binary rewards. Untrusted Python always goes through Kora's sandbox."""
from __future__ import annotations

import ast
import builtins
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
import math
import re
import sys

import rlvr_paths  # noqa: F401
import kora_sandbox as sandbox
from kora_data import END, EOS

# The mathematical language is deliberately small. No evaluation of source code,
# arbitrary TeX macros or general-purpose computer algebra on model output.
_NUMBER = re.compile(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE]([+-]?\d{1,3}))?")
_UNIT = (r"(?:dollars?|cents?|USD|penn(?:y|ies)|euros?|pounds?|lbs?|kg|grams?|g|"
         r"km|cm|mm|m|ft|in|mi|meters?|metres?|feet|foot|inches?|yards?|miles?|"
         r"days?|weeks?|months?|years?|hours?|minutes?|seconds?|hrs?|mins?|s|"
         r"liters?|litres?|mL|L|degrees?|units?|people|students?|books?|apples?|"
         r"marbles?|tickets?|balls?|coins?|items?|points?)")
_SUFFIX = re.compile(
    r"(?:\s|\\[,!;: ]|~)*(?:\\(?:text|mathrm|mbox)\{\s*(?:square\s+|cubic\s+)?" +
    _UNIT + r"\s*\}|" + _UNIT + r"|(?:\^\{?\\circ\}?|°))"
    r"(?:\s*\^\{?[23]\}?)?\s*$", re.I
)


@dataclass(frozen=True)
class Number:
    value: Fraction
    kind: str = "rational"
    approximate: bool = False


def braced(s, pos):
    if pos >= len(s) or s[pos] != "{":
        raise ValueError("expected brace")
    depth = 1
    for i in range(pos + 1, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[pos + 1:i], i + 1
        if depth > 16:
            raise ValueError("brace depth exceeded")
    raise ValueError("unclosed brace")


def final_text(text):
    if not isinstance(text, str) or not text or len(text) > 60_000:
        return ""
    if "<think>" in text or "</think>" in text:
        if text.count("<think>") != 1 or text.count("</think>") != 1:
            return ""
        if not text.lstrip().startswith("<think>") or text.index("<think>") > text.index("</think>"):
            return ""
        text = text.split("</think>", 1)[1]
    return text.strip()


def extract_answer(text):
    """Only a final box or an entire final numeric field can earn credit."""
    text = final_text(text)
    if not text:
        return None
    marks = list(re.finditer(r"\\boxed\s*(?=\{)", text))
    if r"\boxed" in text:
        if len(marks) != 1 or text.count(r"\boxed") != 1:
            return None
        try:
            body, end = braced(text, marks[0].end())
        except ValueError:
            return None
        tail = text[end:].strip().rstrip(".!").strip()
        tail = tail.replace(r"\]", "").replace(r"\)", "").strip("$ ").strip()
        if tail and _SUFFIX.sub("", tail).strip():
            return None
        return body.strip()
    line = text.splitlines()[-1].strip()
    if "####" in line:
        if line.count("####") != 1:
            return None
        line = line.split("####", 1)[1].strip()
    line = re.sub(r"(?i)^(?:therefore,?\s+|thus,?\s+|so,?\s+)?(?:the\s+)?"
                  r"(?:final\s+)?(?:answer|result)(?:\s+is)?\s*[:=]?\s*", "", line)
    return line.rstrip("!.").strip() or None


def _number(s, depth=0):
    if not s or len(s) > 240 or depth > 8:
        raise ValueError("invalid answer size")
    s = s.strip().replace("−", "-").replace(r"\$", "$")
    for left, right in ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")):
        if s.startswith(left) and s.endswith(right):
            s = s[len(left):-len(right)].strip()
    s = _SUFFIX.sub("", s).strip()
    s = s.removeprefix("$").strip().replace("{,}", ",").replace(r"\,", "").replace(r"\!", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    if s.startswith("{"):
        inner, end = braced(s, 0)
        if end == len(s):
            return _number(inner, depth + 1)
    if s.endswith("%"):
        inner = _number(s[:-1].removesuffix("\\").strip(), depth + 1)
        if inner.kind != "rational":
            raise ValueError("invalid percentage")
        return Number(inner.value / 100, approximate=inner.approximate)
    sign = -1 if s.startswith("-") else 1
    if s.startswith(("-", "+")):
        s = s[1:].lstrip()
    if not s or s.startswith(("-", "+")):
        raise ValueError("invalid sign")
    if s.endswith(r"\pi") or s.endswith("π"):
        factor = s.removesuffix(r"\pi").removesuffix("π").strip().removesuffix("*").strip()
        value = _number(factor or "1", depth + 1)
        if value.kind != "rational":
            raise ValueError("unsupported term")
        return Number(sign * value.value, "pi", value.approximate)
    if s.startswith(r"\sqrt"):
        body, end = braced(s, len(r"\sqrt"))
        value = _number(body, depth + 1)
        if end != len(s) or value.kind != "rational" or value.value < 0:
            raise ValueError("invalid square root")
        a, b = math.isqrt(value.value.numerator), math.isqrt(value.value.denominator)
        if Fraction(a*a, b*b) == value.value:
            return Number(sign * Fraction(a, b))
        return Number(sign * value.value, "sqrt")
    if s.startswith(r"\frac"):
        a, end = braced(s, len(r"\frac"))
        while end < len(s) and s[end].isspace():
            end += 1
        b, end = braced(s, end)
        if end != len(s):
            raise ValueError("extra term")
    elif s.count("/") == 1:
        a, b = s.split("/")
    else:
        match = _NUMBER.fullmatch(s)
        if not match or abs(int(match[1] or 0)) > 60 or len(s) > 96:
            raise ValueError("unsupported number")
        return Number(sign * Fraction(s.replace(",", "")), approximate=bool(re.search("[.eE]", s)))
    num, den = _number(a, depth + 1), _number(b, depth + 1)
    if den.kind != "rational" or num.kind == "sqrt" or den.value == 0:
        raise ValueError("unsupported division")
    return Number(sign * num.value / den.value, num.kind, num.approximate or den.approximate)


def canonical(text):
    try:
        return _number(extract_answer(text))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None


def equivalent(text, expected, tolerance=Fraction(1, 1_000_000)):
    a = canonical(text)
    b = expected if isinstance(expected, Number) else canonical(expected)
    if a is None or b is None or a.kind != b.kind:
        return False
    if a.approximate or b.approximate:
        return abs(a.value - b.value) <= tolerance
    return a.value == b.value


def code_answer(text):
    text = final_text(text)
    fence = chr(96) * 3
    if fence in text:
        if text.count(fence) != 2:
            return ""
        block = text.split(fence)[1]
        text = re.sub(r"(?i)^(?:python3?|py)?[ \t]*\r?\n", "", block)
    return text.strip()


def code_policy(code, required=()):
    """Keep declarations separate from the assertion harness in the shared namespace."""
    if not code or len(code) > 32_000:
        return "syntax"
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return "syntax"
    if not sandbox.safe_source(code):
        return "rejected"
    names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    if not names or not set(required).issubset(names):
        return "signature"
    forbidden = set(vars(builtins)) | {"check", "pytest"}
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if any((item.asname or item.name) in forbidden or item.name == "*" for item in node.names):
                return "rejected"
        elif not isinstance(node, ast.FunctionDef) or node.name in forbidden:
            return "rejected"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef)):
            return "rejected"
        if isinstance(node, ast.FunctionDef) and (node.name.startswith(("__", "test_")) or node.decorator_list):
            return "rejected"
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            return "rejected"
    return "ok"


def fourgrams(ids):
    return list(zip(ids, ids[1:], ids[2:], ids[3:]))


def diagnostics(prompt, response):
    body = response[:-1] if response and response[-1] in (EOS, END) else response
    user = set(fourgrams(prompt))
    grams = fourgrams(body)
    counts = Counter(grams)
    distinct = len(counts) / max(len(grams), 1)
    echo = sum(g in user for g in grams) / max(len(grams), 1)
    loop = (len(grams) >= 12 and distinct < 0.30) or max(counts.values(), default=0) >= 12
    return dict(distinct_4=distinct, echo_4=echo, loop=loop,
                eos=bool(response and response[-1] in (EOS, END)), length=len(response))


@dataclass(frozen=True)
class Verdict:
    reward: float
    status: str


def judge_code(code, tests, required=(), timeout=2.5, *, synthetic=False):
    status = code_policy(code, required)
    if status != "ok":
        return status
    if not tests.strip() or "assert" not in tests:
        return "invalid_tests"
    return sandbox.judge(code, tests, timeout=timeout, synthetic=synthetic)["status"]


def verify(task, text, stats, timeout=2.5, *, synthetic=False):
    if not stats["eos"]:
        return Verdict(0., "no_eos")
    if stats["loop"]:
        return Verdict(0., "loop")
    if task.kind == "code":
        status = judge_code(code_answer(text), task.tests, task.required, timeout, synthetic=synthetic)
    elif task.kind == "math":
        status = "pass" if equivalent(text, task.answer) else "wrong"
    else:
        raise ValueError("unknown verifier")
    return Verdict(float(status == "pass"), status)


def preflight():
    if not sys.platform.startswith("linux") or sys.flags.optimize:
        raise RuntimeError("Linux with assertions enabled is required")
    results = sandbox.self_test()
    if any(v["backend"] != "linux-seccomp" for v in results):
        raise RuntimeError("sandbox preflight failed")
    return results


class VerifierPool:
    """Threads dispatch isolated one-shot children. Never reuse an interpreter for candidate code."""

    def __init__(self, workers=4, timeout=2.5, *, synthetic=False):
        if not 1 <= workers <= 32 or not 0 < timeout <= 3:
            raise ValueError("invalid verifier limits")
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="verifier")
        self.timeout, self.synthetic = timeout, synthetic

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def verify_many(self, rows):
        def work(row):
            return verify(*row, timeout=self.timeout, synthetic=self.synthetic)
        return list(self.pool.map(work, rows))

    def validate_references(self, rows):
        def work(row):
            code, tests, required = row
            verdict = judge_code(code, tests, required, self.timeout, synthetic=self.synthetic)
            if verdict != "pass":
                return verdict
            # A syntactically valid but vacuous harness must not reward arbitrary implementations.
            if self.synthetic:
                mutant = sandbox.FIXTURES[1][0]
            else:
                mutant = "\n".join(f"def {name}(*args, **kwargs): return None" for name in required)
            negative = judge_code(mutant, tests, required, self.timeout, synthetic=self.synthetic)
            return "pass" if negative == "fail" else "vacuous"
        return list(self.pool.map(work, rows))
