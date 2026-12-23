"""Paired before/after evaluation. Both policies see identical prompts and test suites."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from rlvr_data import EVAL_COUNTS, evaluation_rows, math_prompt
from rlvr_rollout import NativeRollout, TorchRollout
from rlvr_verify import equivalent
import kora_data as kd
import kora_eval as ke
import kora_sandbox as sandbox
from kora_chat import decode_text
from kora_train import save_json
from run_kora_rs_colab import task as code_task


def evaluation_set(held_out, cfg):
    for key in ("human", "mbpp", "gsm8k", "arc_easy", "piqa"):
        if len(held_out[key]) != EVAL_COUNTS[key]:
            raise RuntimeError("incomplete evaluation split " + key)
    data = dict(held_out)
    if cfg.gsm8k_eval:
        data["gsm8k"] = random.Random(cfg.seed).sample(data["gsm8k"], cfg.gsm8k_eval)
    data["wiki"] = evaluation_rows("wiki")
    if not data["wiki"]:
        raise RuntimeError("missing WikiText-103")
    return data


def generation_inputs(name, rows, tok, context, room):
    if name != "gsm8k":
        items = [code_task(name, r, tok, context, room, True) for r in rows]
        return [(record["ids"], prompt, tests) for record, prompt, tests in items]
    result = []
    for row in rows:
        prompt = math_prompt(row["question"])
        ids = kd.chat_record(tok, [{"role": "user", "content": prompt}], context - room, prompt=True)
        result.append((ids, prompt, row["answer"]))
    return result


def generate_score(name, data, model, tok, engine, pool, cfg):
    room = min(384, model.c.context // 2)
    items = generation_inputs(name, data, tok, model.c.context, room)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    spec = isinstance(engine, NativeRollout) and model.mtp is not None
    ids = engine.generate([items[i][0] for i in order], 1, room, 0., 1., cfg.seed, spec=spec)
    if len(ids) != len(items):
        raise RuntimeError("evaluation lost answers")

    def grade(pair):
        i, tokens = pair
        text = decode_text(tok, tokens)
        _, prompt, expected = items[i]
        if name == "gsm8k":
            return "pass" if equivalent(text, expected) else "wrong"
        # Preserve the published benchmark protocol. Reward-specific EOS, loop and
        # declaration rules do not change the evaluation denominator or parser.
        code = ke.extract_answer(text, prompt, name)
        return sandbox.judge(code, expected, timeout=2.5)["status"]

    counts = Counter(pool.pool.map(grade, zip(order, ids)))
    digest = hashlib.sha256(json.dumps(items, ensure_ascii=True).encode()).hexdigest()
    return dict(n=len(items), passed=counts["pass"], pass1=counts["pass"] / len(items),
                status=dict(counts), generation="chat", spec=spec, inputs_sha256=digest, timing=dict(engine.last))


def evaluate(model, tok, tokenizer, data, pool, cfg, dest, native=None):
    if model.training:
        raise ValueError("evaluation requires eval mode")
    engine = (NativeRollout(model, tokenizer, cfg.batch, executable=native)
              if native is not None else TorchRollout(model, cfg.batch))
    report = {}
    try:
        engine.refresh()
        for name in ("human", "mbpp", "gsm8k"):
            report[name] = generate_score(name, data[name], model, tok, engine, pool, cfg)
            save_json(dest, report)
            print(json.dumps({"evaluation": Path(dest).stem, "task": name, "pass1": report[name]["pass1"]}),
                  flush=True)
    finally:
        engine.close()
    for name in ("arc_easy", "piqa", "wiki"):
        report[name] = ke.evaluate(model, tok, name, data[name], batch=cfg.eval_batch)
        report[name]["rows"] = len(data[name])
        report[name]["inputs_sha256"] = hashlib.sha256(json.dumps(data[name], sort_keys=True).encode()).hexdigest()
        save_json(dest, report)
        print(json.dumps({"evaluation": Path(dest).stem, "task": name, "rows": len(data[name])}), flush=True)
    return report


def compare(before, after):
    scores = {"human": ("pass1",), "mbpp": ("pass1",), "gsm8k": ("pass1",),
              "arc_easy": ("acc", "acc_norm"), "piqa": ("acc", "acc_norm"), "wiki": ("ppl",)}
    result = {}
    for task, metrics in scores.items():
        a, b = before[task], after[task]
        if a["inputs_sha256"] != b["inputs_sha256"] or a.get("n", a.get("rows")) != b.get("n", b.get("rows")):
            raise RuntimeError("unpaired evaluation for " + task)
        result[task] = {m: {"sft": a[m], "rlvr": b[m], "delta": b[m] - a[m],
                            "regression": b[m] > a[m] if m == "ppl" else b[m] < a[m]} for m in metrics}
    return result
