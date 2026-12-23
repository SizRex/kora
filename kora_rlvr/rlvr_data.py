"""Pinned RLVR pools. The only live readers require a disposable Linux /content job."""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
from itertools import islice
import json
import random
import re
from urllib.parse import urlsplit

from rlvr_paths import HERE
import kora_data as kd
import kora_sandbox as sandbox
from rlvr_verify import canonical, code_answer, code_policy, extract_answer

MANIFEST = HERE / "rlvr_manifest.json"
TRAINING = {"mbpp": {"train": 374, "validation": 90}, "kodcode": {"train": 484097},
            "gsm8k": {"train": 7473}, "numina": {"train": 859494}}
EVAL_COUNTS = {**kd.COUNTS, "gsm8k": 1319}
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u0400-\u052f\u2de0-\u2dff\ua640-\ua69f]")


def manifest():
    doc = json.loads(MANIFEST.read_text(encoding="utf8"))
    if doc["version"] != 1 or doc["evaluation_rows"] != EVAL_COUNTS or set(doc["sources"]) != set(TRAINING):
        raise ValueError("unexpected RLVR inventory")
    for key, row in doc["sources"].items():
        expected = {"test": EVAL_COUNTS[key]} if key in ("mbpp", "gsm8k") else {}
        if (row["gated"] is not False or row["partial"] is not False or row["training"] != TRAINING[key]
                or row["reference"] != expected or not re.fullmatch("[0-9a-f]{40}", row["revision"])
                or set(row["shards"]) != set(row["training"]) | set(expected)):
            raise ValueError("unsafe split or incomplete manifest for " + key)
    return doc


def allowed_split(source, split, reference=False):
    key = "reference" if reference else "training"
    row = manifest()["sources"][source]
    if split not in row[key]:
        raise ValueError(f"{source}/{split} is outside the {key} allowlist")
    return row


def pinned_shards(row, split, entries):
    """tree_files also returns unknown split names. Admit only complete, named shards."""
    files = {}
    total = row["shards"][split]
    base = f"https://huggingface.co/datasets/{row['dataset']}/resolve/{row['revision']}/{row['tree']}/"
    for entry in entries:
        url = entry["url"]
        if not url.startswith(base):
            raise ValueError("unapproved source revision")
        m = re.fullmatch(re.escape(split) + r"-(\d{5})-of-(\d{5})\.parquet", url[len(base):])
        if not m:
            continue
        index = int(m[1])
        if (entry["split"] != split or int(m[2]) != total or index in files
                or entry["size"] <= 0 or entry.get("format") != "parquet"):
            raise ValueError("inconsistent shard inventory")
        files[index] = entry
    if set(files) != set(range(total)):
        raise ValueError("incomplete pinned Parquet split")
    return [files[i] for i in range(total)]


@lru_cache(maxsize=12)
def listing(source, split, reference=False):
    kd.cloud_only()
    row = allowed_split(source, split, reference)
    entries = kd.tree_files(row["dataset"], row["tree"], split, row["revision"])
    return pinned_shards(row, split, entries)


def verify_metadata(source, row, hub, size, parquet):
    if (hub.get("gated") is not False or hub.get("private") is not False or hub.get("disabled")
            or hub.get("sha") != row["revision"] or hub.get("id") != row["dataset"]):
        raise RuntimeError("unavailable pinned source " + source)
    for payload in (size, parquet):
        if payload.get("partial") is not False or payload.get("failed") or payload.get("pending"):
            raise RuntimeError("incomplete source " + source)
    sizes = {s["split"]: s["num_rows"] for s in size["size"]["splits"]
             if s["config"] == row["config"] and s["dataset"] == row["dataset"]}
    for split, expected in {**row["training"], **row["reference"]}.items():
        if sizes.get(split) != expected:
            raise RuntimeError(f"unexpected {source}/{split} count")
        files = kd.viewer_files(parquet, source, split)
        matching = [f for f in files if f["split"] == split and f["config"] == row["config"]]
        if len(matching) != row["shards"][split] or any(f["size"] <= 0 for f in matching):
            raise RuntimeError("unexpected viewer inventory")
    return sizes


def inspect_shards(row, split, files, opener=None):
    """Count pinned rows from every Parquet footer without streaming the training set."""
    import pyarrow.parquet as pq

    if opener is None:
        kd.cloud_only()
        opener = kd.Ranges
    count, total_bytes = 0, 0
    for entry in files:
        with opener(entry) as handle:
            if isinstance(handle, kd.Ranges):
                handle.block = 256 * 1024
            if handle.read(4) != b"PAR1":
                raise RuntimeError("invalid Parquet header")
            handle.seek(-4, 2)
            if handle.read(4) != b"PAR1":
                raise RuntimeError("invalid Parquet footer")
            handle.seek(0)
            reader = pq.ParquetFile(handle, pre_buffer=False)
            try:
                if not set(row["columns"]).issubset(reader.schema_arrow.names):
                    raise RuntimeError("missing columns in pinned split")
                if reader.metadata.num_rows < 1:
                    raise RuntimeError("empty shard")
                count += reader.metadata.num_rows
                total_bytes += entry["size"]
            finally:
                reader.close()
    expected = {**row["training"], **row["reference"]}[split]
    if count != expected:
        raise RuntimeError(f"pinned {split} row count {count} != {expected}")
    return dict(files=len(files), rows=count, bytes=total_bytes, columns=row["columns"])


def check_sources(use_kodcode=True):
    kd.cloud_only()
    report = {}
    for source, row in manifest()["sources"].items():
        if source == "kodcode" and not use_kodcode:
            continue
        hub, _ = kd._get_page(f"https://huggingface.co/api/datasets/{row['dataset']}/revision/{row['revision']}")
        query = {"dataset": row["dataset"], "config": row["config"]}
        size, _ = kd._get_page("https://datasets-server.huggingface.co/size", query)
        parquet, _ = kd._get_page("https://datasets-server.huggingface.co/parquet", query)
        verify_metadata(source, row, hub, size, parquet)
        paths = {split: inspect_shards(row, split, listing(source, split, split in row["reference"]))
                 for split in row["shards"]}
        report[source] = dict(revision=row["revision"], gated=False, partial=False, training=row["training"],
                              reference=row["reference"], shards=paths, license=row["license"])
    return report


def stream(source, split, *, reference=False):
    kd.cloud_only()
    import pyarrow.parquet as pq

    row = allowed_split(source, split, reference)
    count = 0
    for entry in listing(source, split, reference):
        with kd.Ranges(entry) as handle:
            reader = pq.ParquetFile(handle, pre_buffer=False)
            try:
                if not set(row["columns"]).issubset(reader.schema_arrow.names):
                    raise RuntimeError("missing columns in " + urlsplit(entry["url"]).path)
                for batch in reader.iter_batches(batch_size=128, columns=row["columns"]):
                    for record in batch.to_pylist():
                        count += 1
                        yield record
            finally:
                reader.close()
    expected = row["reference" if reference else "training"][split]
    if count != expected:
        raise RuntimeError(f"incomplete {source}/{split} ({count} of {expected})")


def evaluation_rows(name):
    kd.cloud_only()
    if name in ("mbpp", "gsm8k"):
        return list(stream(name, "test", reference=True))
    if name not in kd.COUNTS and name != "wiki":
        raise KeyError(name)
    return [row for _, row in kd.rows(name)]


def normalized(text):
    return tuple(re.findall(r"\w+|[^\w\s]", text.lower()))


class Blocklist:
    """Same 13-token normalization as Kora, plus exact short questions and MBPP IDs."""

    def __init__(self):
        self.grams = set()
        self.questions = set()
        self.test_ids = set()
        self.counts = Counter()
        self.digest = hashlib.sha256()

    def add(self, name, row):
        if name == "gsm8k":
            question = row["question"]
            fields = [question, row["answer"], question + " " + row["answer"]]
        else:
            fields = kd.blocked_strings(name, row)
            question = row["question"] if name == "boolq" else fields[0]
        if name == "mbpp":
            key = int(row["task_id"])
            if key in self.test_ids:
                raise ValueError("duplicate MBPP test ID")
            self.test_ids.add(key)
        self.counts[name] += 1
        self.questions.add(normalized(question))
        for field in [name, *fields]:
            text = field or ""
            data = text.encode("utf8")
            self.digest.update(len(data).to_bytes(8, "little"))
            self.digest.update(data)
            self.grams.update(kd.grams(text))

    def blocked(self, question, fields, mbpp_id=None):
        if mbpp_id is not None and int(mbpp_id) in self.test_ids:
            return True
        if normalized(question) in self.questions:
            return True
        return any(kd.contaminated(s, self.grams) for s in (question, *fields) if s)

    def report(self):
        if dict(self.counts) != EVAL_COUNTS or len(self.test_ids) != 500:
            raise RuntimeError(f"incomplete exclusion set {dict(self.counts)}")
        return {"counts": dict(self.counts), "sha256": self.digest.hexdigest(), "grams": len(self.grams)}


def references():
    blocked, held_out = Blocklist(), {}
    for key, expected in EVAL_COUNTS.items():
        rows = evaluation_rows(key)
        if key == "human" and len({r["task_id"] for r in rows}) != expected:
            raise RuntimeError("duplicate or missing HumanEval ID")
        if len(rows) != expected:
            raise RuntimeError(f"reference split {key} has {len(rows)} rows, expected {expected}")
        for row in rows:
            blocked.add(key, row)
        if key in ("human", "mbpp", "gsm8k", "arc_easy", "piqa"):
            held_out[key] = rows
    blocked.report()
    return blocked, held_out


@dataclass(frozen=True)
class Task:
    uid: str
    kind: str
    prompt: str
    tests: str = ""
    required: tuple[str, ...] = ()
    answer: str = ""


def math_prompt(question):
    return question.strip() + "\nGive the final number or fraction in " + r"\boxed{...}."


def _direct_calls(body, names):
    return {node.func.id for statement in body for node in ast.walk(statement)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names}


def executable_suite(solution, tests):
    """Convert simple pytest functions into explicit calls. Skip fixtures and unsupported suites."""
    if len(tests) > 40_000 or len(solution) > 32_000:
        raise ValueError("oversize suite")
    functions = {s.name: s for s in ast.parse(solution).body if isinstance(s, ast.FunctionDef)}
    if not functions or code_policy(solution) != "ok":
        raise ValueError("unsupported solution")
    tree = ast.parse(tests)
    keep, calls, required = [], [], set()
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module in ("solution", "main", "candidate"):
            if any(alias.asname or alias.name not in (*functions, "*") for alias in stmt.names):
                raise ValueError("unsupported import alias")
            continue
        if isinstance(stmt, ast.Import) and all(alias.name == "pytest" for alias in stmt.names):
            continue
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare) and (
            isinstance(stmt.test.left, ast.Name) and stmt.test.left.id == "__name__"
        ):
            continue
        if isinstance(stmt, ast.FunctionDef):
            if (not stmt.name.startswith("test_") or stmt.decorator_list or stmt.args.args
                    or stmt.args.kwonlyargs or stmt.args.posonlyargs or stmt.args.vararg or stmt.args.kwarg
                    or not any(isinstance(n, ast.Assert) for n in stmt.body)):
                raise ValueError("unsupported pytest function")
            required.update(_direct_calls(stmt.body, functions))
            calls.append(ast.Expr(value=ast.Call(func=ast.Name(stmt.name, ast.Load()), args=[], keywords=[])))
        elif isinstance(stmt, ast.Assert):
            required.update(_direct_calls([stmt], functions))
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        elif not isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
            raise ValueError("unsupported test harness")
        keep.append(stmt)
    if not required or not any(isinstance(a, ast.Assert) for a in ast.walk(tree)):
        raise ValueError("no direct assertions on a solution function")
    tree.body = keep + calls
    suite = ast.unparse(ast.fix_missing_locations(tree))
    if not sandbox.safe_source(suite):
        raise ValueError("tests outside sandbox policy")
    signatures = [f"def {name}({ast.unparse(functions[name].args)}):" for name in sorted(required)]
    return suite, tuple(sorted(required)), "\n".join(signatures)


def candidate(source, split, row, blocked, index):
    if split not in TRAINING[source]:
        raise ValueError("forbidden training split")
    code = ""
    mbpp_id = None
    if source == "mbpp":
        mbpp_id = row["task_id"]
        key, question, code = str(mbpp_id), row["text"], row["code"]
        raw_tests = "\n".join([row.get("test_setup_code") or "", *row["test_list"],
                               *(row.get("challenge_test_list") or [])])
    elif source == "kodcode":
        key, question, code = str(row["question_id"]), row["question"], row["solution"]
        raw_tests = row["test"]
    else:
        key = str(index)
        question, solution = ((row["question"], row["answer"]) if source == "gsm8k"
                              else (row["problem"], row["solution"]))
        if (source == "gsm8k" and "####" not in solution) or (source == "numina" and r"\boxed" not in solution):
            return "no_final", None
        answer = extract_answer(solution)
        if not answer or canonical(answer) is None:
            return "unsupported_answer", None
    uid = f"{source}/{split}/{key}"
    if source in ("mbpp", "kodcode"):
        solution = code_answer(code)
        test_source = code_answer(raw_tests) if source == "kodcode" else raw_tests
        tests, required, signatures = executable_suite(solution, test_source)
        prompt = question.strip() + "\nReturn Python only. Implement the following signature:\n" + signatures
        task = Task(uid, "code", prompt, tests, required)
        fields = [code, raw_tests, tests, prompt]
    else:
        task = Task(uid, "math", math_prompt(question), answer=answer)
        fields = [solution, task.prompt, answer]
    if not question.strip() or len(question) > 8000 or any(CONTROL.search(s) for s in fields):
        return "invalid_text", None
    if blocked.blocked(question, fields, mbpp_id):
        return "contaminated", None
    return "candidate", (task, solution if task.kind == "code" else "", normalized(question))


def prompt_ids(tok, task, room):
    return kd.chat_record(tok, [{"role": "user", "content": task.prompt}], room, prompt=True)


def collect(source, split, rows, blocked, pool, limit, max_scan, seen, tok=None, room=1024):
    """Accept only reference-verified Python and canonically checkable math."""
    if split not in TRAINING[source] or min(limit, max_scan) < 1:
        raise ValueError("unsafe split or sample budget")
    accepted, stats, pending = [], Counter(), []

    def flush():
        if not pending:
            return
        codes = [(code, task.tests, task.required) for task, code, _ in pending if task.kind == "code"]
        verdicts = iter(pool.validate_references(codes))
        for task, _, key in pending:
            if task.kind == "code":
                status = next(verdicts)
                if status != "pass":
                    stats["reference_" + status] += 1
                    continue
            if key in seen:
                stats["duplicate"] += 1
                continue
            if len(accepted) == limit:
                stats["over_limit"] += 1
                continue
            seen.add(key)
            accepted.append(task)
            stats["accepted"] += 1
        pending.clear()

    for index, row in enumerate(islice(rows, max_scan)):
        stats["scanned"] += 1
        try:
            reason, item = candidate(source, split, row, blocked, index)
            if item is None:
                stats[reason] += 1
                continue
            if item[2] in seen:
                stats["duplicate"] += 1
                continue
            if tok is not None:
                prompt_ids(tok, item[0], room)
        except OverflowError:
            stats["too_long"] += 1
            continue
        except (ValueError, SyntaxError, TypeError, RecursionError, AttributeError):
            stats["unsupported"] += 1
            continue
        pending.append(item)
        if len(pending) >= min(32, limit - len(accepted)):
            flush()
            if len(accepted) == limit:
                break
    flush()
    if stats["scanned"] != sum(v for k, v in stats.items() if k != "scanned"):
        raise AssertionError("incomplete rejection accounting")
    return accepted, dict(stats)


def prepare(pool, *, limit, max_scan, tok=None, room=1024, use_kodcode=True):
    sources = check_sources(use_kodcode)
    blocked, held_out = references()
    report = dict(sources=sources, exclusions=blocked.report(), splits={})
    tasks, seen = [], set()
    for source in sources:
        for split, count in TRAINING[source].items():
            part, stats = collect(source, split, stream(source, split), blocked, pool, min(count, limit),
                                  max_scan, seen, tok, room)
            report["splits"][source + "/" + split] = stats
            print(json.dumps({"split": f"{source}/{split}", **stats}), flush=True)
            if not part:
                raise RuntimeError(f"no verifiable rows from {source}/{split} in budget: {stats}")
            tasks.extend(part)
    if len(set(t.uid for t in tasks)) != len(tasks):
        raise RuntimeError("duplicate task ID")
    report["pool_sha256"] = hashlib.sha256(json.dumps([asdict(t) for t in tasks], sort_keys=True).encode()).hexdigest()
    report["tasks"] = dict(Counter(t.kind for t in tasks))
    return tasks, held_out, report


def choose_tasks(tasks, count, seed, code_fraction=0.5):
    rng = random.Random(seed)
    code = [t for t in tasks if t.kind == "code"]
    math = [t for t in tasks if t.kind == "math"]
    n = min(len(code), max(count - len(math), round(count * code_fraction)))
    if count > len(tasks):
        raise ValueError("task pool too small for one rollout batch")
    group = rng.sample(code, n) + rng.sample(math, count - n)
    rng.shuffle(group)
    return group
