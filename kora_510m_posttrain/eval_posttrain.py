"""Paired one-sample benchmark evaluation and byte-normalized regression testing."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

from posttrain_common import (BOS, END, EOS, atomic_json, autocast_ctx, digest, hyperparameters,
                              load_policy, resolve_runtime, seed_all, sha256_file)
import numpy as np
import torch

from dataset_manifest import (Codec, decontam_check, jsonl, prompt_ids, prompt_text, read_holdout,
                              validate_license)
from rollout import generate
from stage2_koraflash_mtp import acceptance_totals
from stage4_rlvr_drgrpo import code_grade
from verifier_sandbox import code_answer, verify_math


def paired_bootstrap(candidate, baseline, *, samples=10000, seed=4829):
    """Resample aligned pairs of (numerator, denominator) at the task/document level."""
    x = np.asarray(candidate, dtype=np.float64)
    y = np.asarray(baseline, dtype=np.float64) if baseline is not None else None
    if (samples < 100 or x.ndim != 2 or x.shape[1] != 2 or not len(x)
            or (y is not None and x.shape != y.shape)):
        raise ValueError("Invalid bootstrap pairs or insufficient replications")
    for a in (x, y):
        if a is not None and (not np.isfinite(a).all() or np.any(a[:, 1] <= 0)):
            raise ValueError("Nonfinite metric or empty observation")
    rng = np.random.default_rng(seed)
    point = lambda a: float(a[:, 0].sum() / a[:, 1].sum())
    interval = lambda a: np.quantile(a, [.025, .975], method="linear").tolist()
    boot_x = np.empty(samples)
    boot_y = np.empty(samples)
    for begin in range(0, samples, 128):
        end = min(begin + 128, samples)
        ids = rng.integers(0, len(x), size=(end - begin, len(x)))
        for data, target in ((x, boot_x), (y, boot_y)):
            if data is not None:
                totals = data[ids].sum(axis=1)
                target[begin:end] = totals[:, 0] / totals[:, 1]
    result = dict(estimate=point(x), ci95=interval(boot_x), units=len(x),
                  numerator=float(x[:, 0].sum()), denominator=float(x[:, 1].sum()))
    if y is not None:
        result.update(baseline=point(y), baseline_ci95=interval(boot_y), delta=point(x) - point(y),
                      paired_delta_ci95=interval(boot_x - boot_y))
    return result


def benchmark_prompt(codec, name, task, args):
    if name == "humaneval" and args.humaneval_mode == "completion":
        return [BOS] + codec.encode(task["prompt"])
    content = prompt_text(task)
    if name == "mbpp" and args.mbpp_public_tests:
        public = (task.get("test_list") or task["tests"])[:args.mbpp_public_tests]
        content += "\n" + "\n".join(public)
    return prompt_ids(codec, dict(prompt=content))


@torch.no_grad()
def benchmark(policy, codec, name, tasks, args):
    records, reasons = [], Counter()
    for i, task in enumerate(tasks):
        prefix = benchmark_prompt(codec, name, task, args)
        if len(prefix) + args.max_tokens > policy.model.c.context:
            raise ValueError(f"{name} example {i} does not fit the requested generation horizon")
        prompt = torch.tensor([prefix], device=policy.device)
        r = generate(policy, prompt, args.max_tokens, greedy=True, speculative=args.speculative
                     and policy.flash is not None)
        text = r.texts(codec)[0]
        record = dict(id=str(task.get("task_id", task.get("id", i))), prompt_sha256=digest(prefix),
                      response_sha256=digest(r.ids[0].tolist()), tokens=int(r.mask.sum()),
                      stopped=int(r.ids[0, -1]) in (EOS, END))
        if name == "gsm8k":
            grade = verify_math(text, task["answer"], symbolic=args.symbolic)
            record.update(strict_format=int(grade.strict_format), relaxed_extract=int(grade.relaxed_extract),
                          format_ok=grade.format_ok)
        else:
            solution = (task["prompt"] + text if name == "humaneval" and args.humaneval_mode == "completion"
                        else code_answer(text))
            grade = code_grade(task, solution, per_test=args.per_test, total=args.total_timeout)
            record.update(passed=int(grade.passed), reason=grade.reason, backend=grade.backend)
            reasons[grade.reason] += 1
        records.append(record)
    return dict(records=records, reasons=dict(reasons))


@torch.no_grad()
def natural(policy, codec, rows):
    model = policy.model.eval()
    docs = []
    for i, row in enumerate(rows):
        text = row["text"]
        tokens = codec.encode(text)
        if not tokens or codec.decode(tokens) != text:
            raise ValueError("Natural text must round-trip without normalization or token loss")
        nbytes = len(text.encode("utf-8"))
        stream = [BOS, *tokens]
        nats = 0.
        anchors = matches = 0
        overlap = 0.
        for begin in range(0, len(tokens), model.c.context):
            seq = torch.tensor([stream[begin:begin + model.c.context + 1]], device=policy.device)
            x, y = seq[:, :-1], seq[:, 1:]
            with autocast_ctx(policy.device, getattr(policy, "precision", "fp32")):
                _, info = model(x, y)
            nats += float(info["mix"].double().sum())
            if policy.flash is not None:
                n, k, p = acceptance_totals(policy, x, y)
                anchors += n
                matches += k
                overlap += p
        docs.append(dict(id=str(row.get("id", i)), sha256=digest(text), bytes=nbytes,
                         bits=nats / math.log(2), anchors=anchors, greedy_matches=matches, overlap=overlap))
    return docs


def policy_report(path, sets, manifest, args):
    precision = getattr(args, "precision", "fp32")
    triton_flag = getattr(args, "blackwell_triton", False)
    seed_all(args.seed, args.device, precision=precision)
    policy = load_policy(path, args.device, tokenizer_sha256=sha256_file(args.tokenizer),
                         blackwell_triton=triton_flag, checkpoint_blocks=False, precision=precision)
    codec = Codec(args.tokenizer, policy.model.c, mini=args.mini_fixtures)
    for record in policy.lineage:
        data = record["data"]
        if (data["heldout_sha256"] != digest(manifest) or data["train"]["contamination"]["leaks"]
                or data["mini_fixtures"] != args.mini_fixtures):
            raise ValueError("Incompatible or contaminated training lineage")
    result = dict(checkpoint_sha256=policy.source_sha256, tokenizer_sha256=codec.sha256,
                  has_koraflash=policy.flash is not None, config=policy.model.export_metadata()["config"],
                  lineage=policy.lineage, natural=natural(policy, codec, sets["natural"]))
    for name in ("humaneval", "mbpp", "gsm8k"):
        result[name] = benchmark(policy, codec, name, sets[name], args)
    return result


def compare(candidate, baseline, args):
    def stats(x, y):
        return paired_bootstrap(x, y, samples=args.bootstrap, seed=args.seed)

    metrics = {}
    for name, field, metric in (("humaneval", "passed", "humaneval_pass@1"),
                                ("mbpp", "passed", "mbpp_pass@1"),
                                ("gsm8k", "strict_format", "gsm8k_strict"),
                                ("gsm8k", "relaxed_extract", "gsm8k_flexible")):
        x, y = candidate[name]["records"], baseline[name]["records"]
        if [(i["id"], i["prompt_sha256"]) for i in x] != [(i["id"], i["prompt_sha256"]) for i in y]:
            raise ValueError("Unpaired task IDs or prompts")
        metrics[metric] = stats([(i[field], 1) for i in x], [(i[field], 1) for i in y])
    x, y = candidate["natural"], baseline["natural"]
    if [(i["id"], i["sha256"]) for i in x] != [(i["id"], i["sha256"]) for i in y]:
        raise ValueError("Unpaired natural documents")
    bpb = stats([(i["bits"], i["bytes"]) for i in x], [(i["bits"], i["bytes"]) for i in y])
    metrics["natural_bpb"] = bpb
    if candidate["has_koraflash"]:
        for key, name in (("greedy_matches", "p_accept_greedy"), ("overlap", "p_accept_spec")):
            pairs = [(a, b) for a, b in zip(x, y, strict=True) if a["anchors"]]
            if not pairs:
                raise ValueError("No KoraFlash opportunities in held-out documents")
            before = ([(b[key], b["anchors"]) for _, b in pairs] if baseline["has_koraflash"] else None)
            metrics[name] = stats([(a[key], a["anchors"]) for a, _ in pairs], before)
    else:
        metrics["p_accept_greedy"] = metrics["p_accept_spec"] = None
    rise = bpb["estimate"] / bpb["baseline"] - 1
    return metrics, dict(passed=rise <= args.max_bpb_rise, relative_bpb_rise=rise,
                         max_relative_rise=args.max_bpb_rise)


def parser():
    p = argparse.ArgumentParser(description="Paired Kora post-training evaluation")
    for name in ("checkpoint", "baseline", "tokenizer", "holdout", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--train", type=Path, action="append", default=[], help="Additional JSONL pools to rescan")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto",
                   help="Defaults to bf16 on cuda and fp32 on cpu")
    p.add_argument("--blackwell-triton", action=argparse.BooleanOptionalAction, default=None,
                   help="Enable Blackwell Triton kernels (defaults True on cuda, False on cpu)")
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--speculative", action="store_true")
    p.add_argument("--symbolic", action="store_true")
    p.add_argument("--seed", type=int, default=4829)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--max-bpb-rise", type=float, default=.03)
    p.add_argument("--humaneval-mode", choices=("chat", "completion"), default="completion")
    p.add_argument("--mbpp-public-tests", type=int, choices=(0, 1), default=1)
    p.add_argument("--per-test", type=float, default=2.5)
    p.add_argument("--total-timeout", type=float, default=8.)
    p.add_argument("--mini-fixtures", action="store_true")
    return p


def evaluate(args):
    resolve_runtime(args, default_checkpoint=False)
    if ((args.mini_fixtures and args.device != "cpu") or args.bootstrap < 100 or args.max_tokens < 1
            or not 0 <= args.max_bpb_rise < math.inf or not 0 < args.per_test <= 30
            or not 0 < args.total_timeout <= 300):
        raise ValueError("Invalid evaluation configuration")
    sets, guard, manifest = read_holdout(args.holdout, mini=args.mini_fixtures)
    rescans = []
    for path in args.train:
        rows = list(jsonl(path))
        if not rows:
            raise ValueError("Empty decontamination rescan")
        for row in rows:
            validate_license(row)
        check = decontam_check(rows, guard)
        if check["leaks"]:
            raise ValueError("Evaluation refused due to lexical overlap")
        rescans.append(dict(sha256=sha256_file(path), report=check))
    baseline = policy_report(args.baseline, sets, manifest, args)
    candidate = policy_report(args.checkpoint, sets, manifest, args)
    if not candidate["lineage"] and not rescans:
        raise ValueError("No post-training evidence. Provide the original training JSONL to scan.")
    metrics, regression = compare(candidate, baseline, args)
    hp = hyperparameters(args)
    hp.pop("train", None)
    report = dict(format="kora-posttrain-eval-v1", qualification_only=args.mini_fixtures,
                  protocol=dict(draws_per_task=1, decoding="greedy", bootstrap="paired percentile",
                                confidence=.95, pairing="task ID and prompt digest, or natural document",
                                acceptance="unfiltered T=1, one proposal, valid natural anchors",
                                bpb="sum of target bits divided by raw UTF-8 bytes"),
                  hyperparameters=hp, torch=str(torch.__version__), python=sys.version.split()[0],
                  datasets=manifest, contamination=dict(heldout_sha256=digest(manifest), rescans=rescans,
                      scope="post-training pools only, lexical matches, no pretraining or paraphrase guarantee",
                      lineage=[r["data"]["train"]["contamination"] for r in candidate["lineage"]]),
                  candidate=candidate, baseline=baseline, metrics=metrics, regression_guard=regression)
    atomic_json(args.output, report)
    return report


if __name__ == "__main__":
    report = evaluate(parser().parse_args())
    if not report["regression_guard"]["passed"]:
        raise SystemExit("Natural BPB regression exceeded the configured ceiling")
