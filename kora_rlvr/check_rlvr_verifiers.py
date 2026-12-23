"""Synthetic fixtures only. No corpus requests and no execution of generated Python."""
from __future__ import annotations

import copy
import io
from fractions import Fraction

from check_rlvr_driver import expect
from rlvr_data import (Blocklist, Task, TRAINING, allowed_split, candidate, collect, executable_suite,
                       inspect_shards, manifest, pinned_shards, verify_metadata)
from rlvr_verify import (VerifierPool, canonical, code_policy, diagnostics, equivalent, judge_code,
                         verify)
import kora_data as kd
import kora_sandbox as sandbox


def math():
    yes = [
        ("42", "42"), ("The final answer is -7.", "-7"), ("#### 3,200", "3200"),
        ("first line 100\n-0.125", "-1/8"), ("-1/3", r"\boxed{\frac{-2}{6}}"),
        (r"\boxed{\dfrac{1}{\frac{3}{2}}}", "2/3"), (r"\boxed{1{,}234\,\text{kg}}", "1234"),
        (r"\boxed{2.50\ \mathrm{cm}^{2}}", "5/2"), (r"\(\boxed{1,234.50}\)", "2469/2"),
        ("<think>discard 13</think>\n#### -3", "-3"), ("0.333333", "1/3"),
        (r"Answer: \$12.50", "25/2"), ("-2.5e-2", "-1/40"), ("25%", "0.25"),
        (r"\boxed{-\frac{3}{4}}", "-0.75"), ("3.5 hours", "7/2"),
        (r"\boxed{\sqrt{16}}", "4"), (r"\boxed{\frac{\pi}{3}}", r"\frac{1}{3}\pi"),
        (r"\boxed{\sqrt{2}}", r"\sqrt{2}"), ("0", "-0"),
        ("#### 10000000000000000000000000000001", "10000000000000000000000000000001"),
    ]
    no = [
        ("2+3", "3"), ("0.3333", "1/3"), ("10000000000000001", "10000000000000000"),
        ("-1", "1"), ("1/0", "0"), ("1/3", "333333/1000000"),
        ("0.000002", "0"), ("1,23", "123"), ("1.2.3", "1.23"), ("1 2", "12"),
        ("NaN", "0"), ("inf", "0"), ("2e999999", "2"), ("", "0"),
        (r"\boxed{1}\boxed{2}", "2"), (r"\boxed{1} or 2", "1"), (r"\boxed{2", "2"),
        (r"\boxed{\frac{1}{2}}+1", "1/2"), (r"\boxed{1\text{ or 2}}", "1"),
        ("<think>2", "2"), ("<think>2</think>", "2"), ("1 or 2", "2"),
        (r"\sqrt{-1}", "-1"), ("0.3", r"\frac{\pi}{3}"), ("__import__('os')", "0"),
    ]
    for a, b in yes:
        assert equivalent(a, b), (a, canonical(a), canonical(b))
    for a, b in no:
        assert not equivalent(a, b), (a, b)
    assert canonical("2/4").value == Fraction(1, 2)
    return dict(positive=len(yes), negative=len(no))


def code():
    task = Task("code/fixture", "code", "increment", sandbox.FIXTURES[0][1], ("inc",))
    ok = diagnostics([0, 3, 5, 4], [99, 5])
    assert ok["eos"] and not ok["loop"]
    assert diagnostics([], [123, 1])["eos"]
    assert not diagnostics([], [123, 4])["eos"]
    inputs = [(task, src, ok) for src, _ in sandbox.FIXTURES]
    inputs += [(task, "def inc(:", ok), (task, sandbox.FIXTURES[0][0], diagnostics([], [99])),
               (task, sandbox.FIXTURES[0][0], diagnostics([], [37] * 32 + [5]))]
    with VerifierPool(3, 1.5, synthetic=True) as pool:
        results = pool.verify_many(inputs)
        assert pool.validate_references([(sandbox.FIXTURES[0][0], task.tests, task.required)]) == ["pass"]
    assert [r.status for r in results] == ["pass", "fail", "timeout", "syntax", "no_eos", "loop"]
    assert [r.reward for r in results] == [1., 0., 0., 0., 0., 0.]
    assert code_policy("import os\ndef inc(x): return x+1") == "rejected"
    assert code_policy("def inc(x): return x+1\ndef check(x): return True") == "rejected"
    assert code_policy("def inc(x): return x+1\nassert True") == "rejected"
    assert code_policy("def other(x): return x+1", ("inc",)) == "signature"
    expect(ValueError, lambda: judge_code("def inc(y): return 3", task.tests, synthetic=True))
    assert verify(Task("m", "math", "add", answer="2"), r"\boxed{2}", ok).reward == 1.
    assert verify(Task("m", "math", "add", answer="2"), "2", inputs[-1][2]).reward == 0.
    return dict(status=[r.status for r in results], execution="fixed-fixtures-only", arbitrary_code=False)


def data():
    import pyarrow as pa
    import pyarrow.parquet as pq

    synthetic = io.BytesIO()
    pq.write_table(pa.table({"q": ["one", "two"], "x": [1, 2]}), synthetic)
    source = dict(data=synthetic.getvalue(), size=len(synthetic.getvalue()))
    schema = dict(columns=["q", "x"], training={"train": 4}, reference={})

    def opener(entry):
        return io.BytesIO(entry["data"])

    assert inspect_shards(schema, "train", [source, source], opener)["rows"] == 4
    expect(RuntimeError, lambda: inspect_shards(schema, "train", [source], opener))
    expect(RuntimeError, lambda: inspect_shards({**schema, "columns": ["absent"]}, "train", [source], opener))
    expect(RuntimeError, lambda: inspect_shards(schema, "train", [{**source, "data": b"PAR1oops"}], opener))
    info = manifest()
    assert sum(sum(row.values()) for row in TRAINING.values()) == 1_351_528
    for key, row in info["sources"].items():
        splits = {**row["training"], **row["reference"]}
        hub = dict(gated=False, private=False, id=row["dataset"], sha=row["revision"])
        size = dict(partial=False, size={"splits": [dict(split=k, num_rows=n, dataset=row["dataset"],
                                                           config=row["config"]) for k, n in splits.items()]})
        parquet = dict(partial=False, parquet_files=[dict(split=k, size=1, config=row["config"], url="mock")
                                                     for k, count in row["shards"].items() for _ in range(count)])
        assert verify_metadata(key, row, hub, size, parquet) == splits
        expect(RuntimeError, lambda: verify_metadata(key, row, {**hub, "gated": True}, size, parquet))
        expect(RuntimeError, lambda: verify_metadata(key, row, hub, size, {**parquet, "partial": True}))
        expect(RuntimeError, lambda: verify_metadata(key, row, hub, {**size, "partial": True}, parquet))
        mismatch = copy.deepcopy(size)
        mismatch["size"]["splits"][0]["num_rows"] -= 1
        expect(RuntimeError, lambda: verify_metadata(key, row, hub, mismatch, parquet))
        total = row["shards"]["train"]
        base = f"https://huggingface.co/datasets/{row['dataset']}/resolve/{row['revision']}/{row['tree']}/"
        entries = [dict(split="train", size=3, format="parquet", url=base + f"train-{i:05d}-of-{total:05d}.parquet")
                   for i in range(total)]
        entries.append(dict(split="train", size=3, format="parquet",
                            url=base + "use_with_caution-00000-of-00001.parquet"))
        assert len(pinned_shards(row, "train", entries)) == total
        expect(ValueError, lambda: pinned_shards(row, "train", entries[1:]))
        expect(ValueError, lambda: allowed_split(key, "test"))
        expect(ValueError, lambda: allowed_split(key, "use_with_caution"))
    assert allowed_split("mbpp", "validation")["training"]["validation"] == 90
    expect(ValueError, lambda: allowed_split("mbpp", "prompt"))
    blocked = Blocklist()
    stem = "one two three four five six seven eight nine ten eleven twelve"
    he = "synthetic_human " + stem
    mb = "synthetic_mbpp " + stem
    gs = "synthetic_gsm " + stem
    blocked.add("human", dict(prompt=he, canonical_solution="    return 17", test="assert x == 17"))
    blocked.add("mbpp", dict(text=mb, task_id=11, code="def f(x): return x", test_list=["assert f(1) == 1"]))
    blocked.add("gsm8k", dict(question=gs, answer="#### 21"))
    for text in (he, mb, gs):
        altered = "new preface\n" + text.upper().replace(" ", "\n   ") + " additional suffix"
        assert kd.contaminated(altered, blocked.grams)
        assert blocked.blocked("unrelated", [altered])
        assert blocked.blocked(altered, [])
        assert candidate("gsm8k", "train", dict(question=altered, answer="#### 3"), blocked, 1)[0] == "contaminated"
    assert not blocked.blocked(stem, [])
    assert blocked.blocked("different", [], 11)
    blocked.add("gsm8k", dict(question="One small question?", answer="#### 0"))
    assert blocked.blocked("ONE\nsmall question ?", [])
    assert "contaminated" == candidate("numina", "train",
                                       dict(problem="clean", solution=gs + "\n" + r"\boxed{2}"), blocked, 1)[0]
    expect(RuntimeError, blocked.report)
    for name in ("arc_easy", "arc_challenge"):
        blocked.add(name, dict(question=name + " " + stem, choices={"text": ["a", "b"]}))
    blocked.add("hella", dict(ctx_a="hella", ctx_b=stem, endings=["a", "b"]))
    blocked.add("piqa", dict(goal="piqa " + stem, sol1="a", sol2="b"))
    blocked.add("boolq", dict(passage="boolq " + stem, question="ask"))
    blocked.add("lambada", dict(text="lambada " + stem))
    for name in ("arc_easy", "arc_challenge", "hella", "piqa", "boolq", "lambada"):
        assert blocked.blocked("context " + name + " " + stem, [])
    expect(ValueError, lambda: candidate("mbpp", "test", {}, blocked, 1))
    expect(ValueError, lambda: candidate("gsm8k", "test", {}, blocked, 1))
    solution = "def squared(n): return n*n"
    tests = "from solution import squared\nimport pytest\ndef test_sq():\n    assert squared(3)==9"
    suite, required, signatures = executable_suite(solution, tests)
    assert "test_sq()" in suite.splitlines()[-1] and "import" not in suite
    assert required == ("squared",) and signatures == "def squared(n):"
    for unsupported in ("assert True", "pass", "def test_sq(x): assert squared(x)==1", "import os\nassert squared(1)"):
        expect(ValueError, lambda: executable_suite(solution, unsupported))
    row = dict(question_id="fixture", question="Return the square of an integer.", solution=solution, test=tests)
    reason, (task, _, _) = candidate("kodcode", "train", row, blocked, 0)
    assert reason == "candidate" and "return n*n" not in task.prompt and "assert" not in task.prompt
    fenced = {**row, "test": chr(96) * 3 + "python\n" + tests + "\n" + chr(96) * 3}
    assert candidate("kodcode", "train", fenced, blocked, 1)[0] == "candidate"
    mbpp = dict(text="Square the input.", task_id=601, code=solution, test_list=["assert squared(3)==9"])
    assert candidate("mbpp", "train", mbpp, blocked, 0)[0] == "candidate"
    assert candidate("mbpp", "validation", {**mbpp, "task_id": 11}, blocked, 0)[0] == "contaminated"

    class FakePool:
        @staticmethod
        def validate_references(rows):
            return ["pass", "fail"][:len(rows)]

    rows = [row, {**row, "question_id": "bad", "question": "Failing reference."}]
    tasks, stats = collect("kodcode", "train", rows, blocked, FakePool(), 2, 20, set())
    assert len(tasks) == 1 and stats["reference_fail"] == 1
    tasks, stats = collect("gsm8k", "train", [dict(question=q, answer="#### 5")
                                               for q in (gs, "How much?", "how MUCH ?")],
                           blocked, FakePool(), 3, 50, set())
    assert len(tasks) == 1 and stats["contaminated"] == 1 and stats["duplicate"] == 1
    return dict(reference_sources=list(blocked.counts), synthetic_grams=len(blocked.grams),
                counts_checked=True, split_enforcement=True, short_question=True,
                rejected_partial=True, reference_failure_filtered=True)
