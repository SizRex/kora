"""Stage 4. On-policy, group-filtered Dr.GRPO with exact verified behavior scores."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

from posttrain_common import (Run, Update, autocast_ctx, check_args, digest, load_policy,
                              sha256_file, train_args)
import torch

from dataset_manifest import Codec, prompt_ids, training_data
from policy_math import PointerRows, kl_div, policy_law, route_trace, target_rows, trace_tensor
from rollout import Rollout, generate
from verifier_sandbox import code_answer, reference_answer, verify_math, verify_python


def advantages(rewards, *, norm_std=False):
    """Dr.GRPO centers by group. Optional population std scaling is explicit."""
    if rewards.ndim != 2 or rewards.size(1) < 2 or not bool(rewards.isfinite().all()):
        raise ValueError("Require finite [prompts, group_size >= 2] rewards")
    rewards = rewards.float()
    centered = rewards - rewards.mean(1, keepdim=True)
    live = rewards.amax(1) != rewards.amin(1)
    if norm_std:
        centered = centered / rewards.std(1, keepdim=True, correction=0).clamp_min(1e-8)
    return centered.masked_fill(~live[:, None], 0.), live


def clipped_objective(logp, old, advantage, mask, *, low=.20, high=.28):
    """Asymmetric PPO, preserving the negative-advantage branch of the minimum."""
    ratio = (logp - old.detach()).exp()
    clipped = ratio.clamp(1. - low, 1. + high)
    a = advantage.detach().unsqueeze(1)
    gain = torch.minimum(ratio * a, clipped * a)
    return -gain.masked_fill(~mask, 0.), ((ratio != clipped) & mask)


def objective_sum(losses, mask, *, max_tokens, samples, classic=False):
    """A fixed global horizon keeps each valid token's coefficient independent of length."""
    if max_tokens < mask.size(1) or samples < len(mask):
        raise ValueError("Invalid response horizon or group denominator")
    rows = losses.masked_fill(~mask, 0.).sum(1)
    if classic:
        return (rows / mask.sum(1).clamp_min(1)).sum() / samples
    return rows.sum() / (samples * max_tokens)


def test_programs(task):
    setup = task.get("test_setup_code", "") or ""
    if task.get("test"):
        entry = task["entry_point"]
        if not entry.isidentifier() or entry.startswith("_"):
            raise ValueError("Invalid HumanEval entry point")
        programs = [task["test"] + f"\ncheck({entry})"]
    else:
        programs = task.get("tests") or task.get("test_list")
    if not isinstance(programs, list) or not programs:
        raise ValueError("Missing executable tests")
    return [setup + "\n" + test if setup else test for test in programs]


def code_grade(task, solution, *, per_test=2.5, total=8.):
    return verify_python(solution, test_programs(task), entry=task.get("entry_point"),
                         per_test=per_test, total=total)


def validate_task(task, *, per_test=2.5, total=8.):
    if task.get("kind") == "math":
        if reference_answer(task["answer"]) is None:
            raise ValueError("Unsupported numeric reference")
    elif task.get("kind") == "python":
        entry = task.get("entry_point")
        solution = task.get("solution") or task.get("code")
        if not entry or not solution:
            raise ValueError("Training code requires an entry point and verifiable reference solution")
        if not code_grade(task, solution, per_test=per_test, total=total).passed:
            raise ValueError("Python reference solution failed")
        stub = f"def {entry}(*args, **kwargs):\n    return None"
        if code_grade(task, stub, per_test=per_test, total=total).passed:
            raise ValueError("Vacuous Python task")
    else:
        raise ValueError("Supported RLVR kinds are math and python")


@dataclass
class Group:
    task: dict
    rollout: Rollout
    rewards: torch.Tensor
    formats: int
    task_hash: str


def collect(policy, codec, task, args):
    prompt = prompt_ids(codec, task)
    prompt = torch.tensor([prompt], dtype=torch.long, device=policy.device).expand(args.group_size, -1)
    rollout = generate(policy, prompt, args.max_tokens, temperature=args.temperature,
                       allowed=task.get("allowed_ids"), speculative=args.speculative)
    rewards, formats = [], 0
    cache = {}
    for text in rollout.texts(codec):
        if text not in cache:
            if task["kind"] == "math":
                grade = verify_math(text, task["answer"])
                cache[text] = grade.strict_format, grade.format_ok
            else:
                result = code_grade(task, code_answer(text), per_test=args.per_test, total=args.total_timeout)
                cache[text] = result.passed, result.format_ok
        passed, formatted = cache[text]
        rewards.append(float(passed))
        formats += int(formatted)
    return Group(task, rollout, torch.tensor(rewards, device=policy.device), formats, digest(task))


def behavior_inputs(rollout, take):
    prompt = rollout.prompt[take]
    ids = torch.cat((prompt, rollout.ids[take, :-1]), 1)
    start = prompt.size(1) - 1
    return ids, start


def teacher_scores(model, rollout, take, *, reference=None, temperature=1., allowed=None, chunk=32,
                   precision="fp32"):
    """Rebuild the same filtered target law, including historical source duplicates."""
    if model.training:
        raise ValueError("Training gradients require eval mode for deterministic routing")
    ids, start = behavior_inputs(rollout, take)
    with autocast_ctx(ids.device, precision):
        with route_trace(model) as trace:
            h, info = model.features(ids)
    selected = trace_tensor(trace, ids)
    rows = PointerRows(model, ids, h, info)
    with torch.no_grad(), autocast_ctx(ids.device, precision):
        ref = target_rows(reference, ids) if reference is not None else None
    logps, kl = [], []
    for cols in torch.arange(start, ids.size(1), device=ids.device).split(chunk):
        logp = policy_law(rows.logp(cols), temperature, allowed)
        token = rollout.ids[take][:, cols - start]
        chosen = logp.gather(-1, token[..., None]).squeeze(-1)
        valid = rollout.mask[take][:, cols - start]
        logps.append(chosen.masked_fill(~valid, 0.))
        if ref is not None:
            with torch.no_grad():
                logref = policy_law(ref.logp(cols), temperature, allowed)
            kl.append(kl_div(logp, logref).masked_fill(~valid, 0.))
    scores = torch.cat(logps, 1)
    return scores, torch.cat(kl, 1) if kl else torch.zeros_like(scores), selected


def parity(logp, routes, rollout, take, *, tol=1e-4):
    mask = rollout.mask[take]
    error = float((logp.detach() - rollout.logp[take])[mask].abs().max())
    # A different prompt route can change later KV even when generated IDs agree.
    route_mask = torch.nn.functional.pad(mask, (rollout.prompt.size(1) - 1, 0), value=True)
    changes = int((routes != rollout.routes[take])[route_mask].sum())
    if not math.isfinite(error) or error >= tol or changes:
        raise RuntimeError(f"Behavior replay mismatch, max logp error {error}, expert IDs changed {changes}")
    return error


@torch.no_grad()
def router_drift(model, groups, batch, *, precision="fp32"):
    changed, total = 0, 0
    for group in groups:
        r = group.rollout
        for offset in range(0, len(r.ids), batch):
            take = slice(offset, offset + batch)
            ids, start = behavior_inputs(r, take)
            with autocast_ctx(ids.device, precision), route_trace(model) as trace:
                model.features(ids)
            routes = trace_tensor(trace, ids)[:, start:]
            diff = (routes != r.routes[take][:, start:]).any(-1)[r.mask[take]]
            changed += int(diff.sum())
            total += diff.numel()
    return changed / max(total, 1)


def collection_metrics(groups, live):
    rewards = torch.stack([g.rewards for g in groups])
    tokens = sum(int(g.rollout.mask.sum()) for g in groups)
    return {
        "pass@1": float(rewards.double().mean()),
        "pass@1_first": float(rewards[:, 0].double().mean()),
        "pass@G": float(rewards.amax(1).double().mean()),
        "format_rate": sum(g.formats for g in groups) / rewards.numel(),
        "mean_response_len": tokens / rewards.numel(),
        "zero_var_group_frac": float((~live).double().mean()),
        "entropy": sum(float(g.rollout.entropy.double().sum()) for g in groups) / tokens,
        "drafted": sum(g.rollout.drafted for g in groups),
        "accepted": sum(g.rollout.accepted for g in groups),
        "group_ids": [g.task_hash for g in groups],
        "group_kinds": [g.task["kind"] for g in groups],
        "rewards": rewards.tolist(),
        "active_groups": int(live.sum()),
        "response_tokens": tokens,
    }


def update_groups(policy, reference, opt, groups, args):
    adv, live = advantages(torch.stack([g.rewards for g in groups]), norm_std=args.norm_std or args.classic_grpo)
    metrics = collection_metrics(groups, live)
    active = [(g, a) for g, a, keep in zip(groups, adv, live.tolist(), strict=True) if keep]
    if not active:
        return dict(metrics, skipped=True, grad_norm=0., loss=0., kl_div=None, clip_frac=None,
                    moe_router_drift=None, replay_max_diff=None, optimizer_updates=0)
    samples = len(active) * args.group_size
    total_tokens = sum(int(g.rollout.mask.sum()) for g, _ in active)
    errors, norms, losses = [], [], []
    clips = divergence = 0.
    model = policy.model.eval()
    precision = getattr(policy, "precision", "fp32")
    tol = 2e-3 if (model.emb.weight.is_cuda and precision == "bf16") else 1e-4
    for epoch in range(min(args.epochs, args.steps - opt.step)):
        opt.zero()
        total = 0.
        for group, a in active:
            r = group.rollout
            for offset in range(0, args.group_size, args.microbatch):
                take = slice(offset, offset + args.microbatch)
                mask = r.mask[take]
                current, kl, routes = teacher_scores(
                    model, r, take, reference=reference, temperature=args.temperature,
                    allowed=group.task.get("allowed_ids"), precision=precision)
                if epoch == 0:
                    errors.append(parity(current, routes, r, take, tol=tol))
                objective, clipped = clipped_objective(
                    current, r.logp[take], a[take], mask, low=args.clip_low, high=args.clip_high)
                loss = objective_sum(objective + args.beta_kl * kl, mask, max_tokens=args.max_tokens,
                                     samples=samples, classic=args.classic_grpo)
                loss.backward()
                total += float(loss.detach())
                clips += int(clipped.sum())
                if reference is not None:
                    divergence += float(kl.detach().double().sum())
                else:
                    # Nonnegative sampled KL(old || current) for reference-free PPO.
                    delta = (current.detach() - r.logp[take])[mask].double()
                    divergence += float((delta.expm1() - delta).sum())
        norms.append(opt.commit(total))
        losses.append(total)
    drift = router_drift(model, [g for g, _ in active], args.microbatch, precision=precision)
    return dict(metrics, skipped=False, grad_norm=max(norms), loss=sum(losses) / len(losses),
                kl_div=divergence / (total_tokens * len(norms)),
                kl_kind="exact_policy_to_reference" if reference is not None else "sampled_old_to_policy",
                clip_frac=clips / (total_tokens * len(norms)), moe_router_drift=drift,
                replay_max_diff=max(errors), optimizer_updates=len(norms))


def parser():
    p = train_args("stage4", lr=3e-6, steps=200)
    p.set_defaults(save_every=10)
    p.add_argument("--prompts", type=int, default=4)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--microbatch", type=int, default=2)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--epochs", type=int, default=1, help="PPO passes on each fixed collection")
    p.add_argument("--max-cycles", type=int, default=0, help="Zero uses ten collections per requested step")
    p.add_argument("--clip-low", type=float, default=.20)
    p.add_argument("--clip-high", type=float, default=.28)
    p.add_argument("--beta-kl", type=float, default=.02)
    p.add_argument("--norm-std", action="store_true")
    p.add_argument("--classic-grpo", action="store_true", help="Std scaling and per-response averaging")
    p.add_argument("--speculative", action="store_true")
    p.add_argument("--per-test", type=float, default=2.5)
    p.add_argument("--total-timeout", type=float, default=8.)
    return p


def train(args):
    started = time.monotonic()
    check_args(args)
    if (args.group_size < 2 or min(args.prompts, args.max_tokens, args.microbatch, args.epochs) < 1
            or args.max_cycles < 0 or not 0 < args.clip_low < 1 or not 0 < args.clip_high < 1
            or not 0 <= args.beta_kl <= 10 or not 0 < args.temperature <= 10):
        raise ValueError("Invalid Dr.GRPO settings")
    policy = load_policy(args.init, args.device, tokenizer_sha256=sha256_file(args.tokenizer),
                         blackwell_triton=args.blackwell_triton,
                         checkpoint_blocks=args.checkpoint_blocks, precision=args.precision)
    policy.model.eval()
    policy.freeze_drafts()
    codec = Codec(args.tokenizer, policy.model.c, mini=args.mini_fixtures)
    sets, report = training_data(args)
    tasks = sets["train"]
    reference = copy.deepcopy(policy.model).eval().requires_grad_(False) if args.beta_kl else None
    opt = Update(policy, args.steps, args.lr, args.weight_decay, max_norm=args.max_grad_norm)
    run = Run(args, policy, opt, report, started=started)
    checked = set()
    while run.remaining() and run.cycle < (args.max_cycles or 10 * args.steps):
        groups = []
        for i in range(args.prompts):
            idx = (run.cursor + i) % len(tasks)
            task = tasks[idx]
            if idx not in checked:
                validate_task(task, per_test=args.per_test, total=args.total_timeout)
                checked.add(idx)
            groups.append(collect(policy, codec, task, args))
        metrics = update_groups(policy, reference, opt, groups, args)
        run.record(metrics, args.prompts)
    return run.finish()


if __name__ == "__main__":
    result = train(parser().parse_args())
    if not result["complete"]:
        raise SystemExit("RLVR stopped at a checkpoint before reaching its update horizon")
