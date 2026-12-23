"""Kora Dr. GRPO with DAPO asymmetric clipping and a frozen SFT reference."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

from rlvr_config import Settings
from rlvr_data import choose_tasks, prompt_ids
from rlvr_rollout import mix64
from rlvr_verify import diagnostics
import torch
import kora_model as km
import kora_train as kt
from kora_chat import decode_text


@dataclass
class Sample:
    prompt: list[int]
    response: list[int]
    reward: float
    status: str
    kind: str
    stats: dict


def pack(samples, device):
    """Shift by one. The final prompt state predicts the first supervised token."""
    length = max(len(s.prompt) + len(s.response) - 1 for s in samples)
    x = torch.full((len(samples), length), km.BOS, dtype=torch.long)
    y = torch.full_like(x, -100)
    single = True
    for i, sample in enumerate(samples):
        if not sample.prompt or sample.prompt[0] != km.BOS or not sample.response:
            raise ValueError("invalid trajectory")
        ids = sample.prompt + sample.response
        x[i, :len(ids)-1] = torch.tensor(ids[:-1])
        single &= km.BOS not in ids[1:-1]
        # Never train a prompt, padding, a generated BOS, or anything after that boundary.
        stop = sample.response.index(km.BOS) if km.BOS in sample.response else len(sample.response)
        start = len(sample.prompt) - 1
        if stop:
            y[i, start:start+stop] = torch.tensor(sample.response[:stop])
    return x.to(device), y.to(device), km._SINGLE if single else None


def log_probs(model, x, labels, isolated=None, *, draft=False):
    """Project only assistant positions. Probability and gate arithmetic stay in FP32."""
    if model.training:
        raise ValueError("rollout scoring requires disabled dropout")
    valid = labels >= 0
    pos = valid.nonzero(as_tuple=True)
    target = labels[pos]
    if not target.numel():
        raise ValueError("no response tokens")
    h, info = model.features(x, isolated=isolated)
    pointer = info["pointer"]
    guarded = pointer is not None and "guard_weight" in pointer
    ce, peak = km.chunked_ce(h[pos], model.emb.weight, target, model.c.chunk_tokens, guarded)
    lam = torch.zeros_like(ce)
    if pointer is not None:
        gate, enabled, lam = km.apply_confidence(pointer, peak, pos)
        # Repeated occurrences of the same symbol contribute their combined mass.
        mass = (pointer["alpha"][pos] * (pointer["src"][pos[0]] == target[:, None])).sum(-1)
        ce = km.mix_nll(ce, mass, gate, enabled)
    lp = h.new_zeros(labels.shape, dtype=torch.float32).index_put(pos, -ce)
    copy = torch.zeros_like(lp).index_put(pos, lam.detach())
    draft_lp = torch.zeros_like(lp)
    if draft:
        if model.mtp is None:
            raise ValueError("MTP anchor requested without MTP")
        eligible = valid & (x != km.BOS)
        eligible[:, 0] = False
        dp = eligible.nonzero(as_tuple=True)
        if dp[0].numel():
            dh = model.mtp(h, x, model, isolated=isolated)
            draft_ce, _ = km.chunked_ce(dh[dp], model.emb.weight, labels[dp], model.c.chunk_tokens, False)
            draft_lp = draft_lp.index_put(dp, -draft_ce)
    return lp, copy, draft_lp


def advantages(rewards):
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError("expected M groups of G >= 2 rewards")
    adv = rewards - rewards.mean(1, keepdim=True)
    active = rewards.amax(1) != rewards.amin(1)
    return adv, active


def policy_terms(live, old, ref, advantage, mask, cfg):
    """Unreduced response terms. The caller supplies one denominator for the entire update."""
    if live.shape != mask.shape or live.shape != old.shape or live.shape != ref.shape:
        raise ValueError("inconsistent scores")
    ratio = (live - old.detach()).masked_fill(~mask, 0).exp()
    clipped = ratio.clamp(1.0 - cfg.clip_low, 1.0 + cfg.clip_high)
    gain = torch.minimum(ratio * advantage[:, None], clipped * advantage[:, None])
    log_r = (ref.detach() - live).masked_fill(~mask, 0)
    k3 = torch.expm1(log_r) - log_r
    objective = (-gain + cfg.beta * k3).masked_fill(~mask, 0.)
    return objective, k3, (ratio != clipped) & mask


def learning_rate(cfg, step):
    warm = math.ceil(cfg.steps * cfg.warmup)
    if step <= warm:
        return cfg.lr * step / max(1, warm)
    p = max(0, step - max(1, warm)) / max(1, cfg.steps - max(1, warm))
    return cfg.lr * (0.1 + 0.9 * (1.0 + math.cos(math.pi * p)) / 2)


def make_optimizer(policy, cfg):
    policy.eval()
    if policy.mtp is not None:
        policy.mtp.requires_grad_(bool(cfg.mtp_anchor))
    return torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad),
                             lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.01,
                             fused=policy.emb.weight.is_cuda)


def routing_state(model):
    return {name: buf.detach().clone() for name, buf in model.named_buffers()
            if name.startswith("semantic.") and name.rsplit(".", 1)[-1] in {"b1", "b2", "ema1", "ema2"}}


def assert_frozen(model, before):
    current = dict(model.named_buffers())
    if any(not torch.equal(current[key], value) for key, value in before.items()):
        raise RuntimeError("semantic routing state changed")


def optimize(policy, reference, optimizer, samples, cfg, step):
    """The first live forward is also the old policy. No weights move until all shards backprop."""
    if (reference is policy or reference.training or any(p.requires_grad for p in reference.parameters())
            or policy.training or len(samples) % cfg.group_size):
        raise ValueError("invalid policy/reference or incomplete group")
    rewards = torch.tensor([s.reward for s in samples], dtype=torch.float32).view(-1, cfg.group_size)
    adv, active = advantages(rewards)
    indexed = [(s, float(a)) for s, a, keep in zip(samples, adv.flatten(), active.repeat_interleave(cfg.group_size))
               if bool(keep)]
    lr = learning_rate(cfg, step)
    empty = dict(skipped=True, grad_norm=0., kl_div=0., clip_frac=0., copy_lambda=0., loss=0., lr=lr,
                 active_groups=0, response_tokens=0, normalizer=0, optimizer_steps=0)
    if not indexed:
        return empty
    # Sorting changes padding only. Advantages were computed before reordering.
    indexed.sort(key=lambda pair: len(pair[0].prompt) + len(pair[0].response))
    device = policy.emb.weight.device
    pieces = []
    n_tokens = positives = draft_count = 0
    for off in range(0, len(indexed), cfg.micro_batch):
        rows, values = zip(*indexed[off:off + cfg.micro_batch])
        x, y, isolated = pack(rows, device)
        mask = y >= 0
        count = int(mask.sum())
        if not count:
            continue
        positive = mask & torch.tensor([row.reward == 1 for row in rows], device=device)[:, None]
        draft_mask = positive & (x != km.BOS)
        draft_mask[:, 0] = False
        n_tokens += count
        positives += int(positive.sum())
        draft_count += int(draft_mask.sum())
        pieces.append((x, y, isolated, torch.tensor(values, device=device), mask, positive, draft_mask))
    if not n_tokens:
        return empty
    denom = len(indexed) * cfg.max_tokens if cfg.normalization == "fixed" else n_tokens
    before = routing_state(policy)
    for group in optimizer.param_groups:
        group["lr"] = lr
    fixed = []
    for epoch in range(cfg.epochs):
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(6, device=device, dtype=torch.float64)
        for i, (x, y, isolated, adv_i, mask, positive, draft_mask) in enumerate(pieces):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if not epoch:
                    with torch.no_grad():
                        ref = log_probs(reference, x, y, isolated)[0]
                live, lam, draft = log_probs(policy, x, y, isolated, draft=bool(cfg.mtp_anchor))
                if not epoch:
                    fixed.append((live.detach(), ref))
                old, ref = fixed[i]
                terms, kl, clipped = policy_terms(live, old, ref, adv_i, mask, cfg)
                # Positive trajectories provide optional supervised preservation targets.
                sft_loss = -live.masked_fill(~positive, 0.).sum() / max(1, positives)
                mtp_loss = -draft.masked_fill(~draft_mask, 0.).sum() / max(1, draft_count)
                loss = terms.sum() / denom + cfg.mtp_anchor * mtp_loss + cfg.sft_anchor * sft_loss
            loss.backward()
            with torch.no_grad():
                totals += torch.stack((loss, kl.sum(), clipped.sum(), lam.sum(), sft_loss, mtp_loss)).double()
        grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        if not bool(torch.isfinite(totals).all()):
            raise FloatingPointError("nonfinite policy objective")
        optimizer.step()
    assert_frozen(policy, before)
    loss, kl, clips, copy, sft_loss, mtp_loss = totals.tolist()
    return dict(skipped=False, active_groups=int(active.sum()), response_tokens=n_tokens, normalizer=denom,
                loss=loss, kl_div=kl / n_tokens, clip_frac=clips / n_tokens, copy_lambda=copy / n_tokens,
                grad_norm=float(grad), lr=lr, sft_nll=sft_loss, mtp_nll=mtp_loss, optimizer_steps=cfg.epochs)


def collect_rollouts(policy, tok, tasks, engine, pool, cfg, cycle):
    """Keep all attempts in telemetry. Only complete groups with reward variation can update."""
    engine.refresh()
    samples, attempted, used, timings = [], [], set(), []
    room = min(cfg.max_prompt, policy.c.context - cfg.max_tokens)
    if room < 1:
        raise ValueError("no prompt space")
    for round_index in range(cfg.resample_rounds + 1):
        need = cfg.prompts - len(samples) // cfg.group_size
        available = [t for t in tasks if t.uid not in used]
        if not need or not available:
            break
        seed = mix64(cfg.seed + cycle * 65536 + round_index)
        group = choose_tasks(available, min(need, len(available)), seed, cfg.code_fraction)
        used.update(t.uid for t in group)
        prompts = [prompt_ids(tok, task, room) for task in group]
        responses = engine.generate(prompts, cfg.group_size, cfg.max_tokens, cfg.temperature, cfg.top_p, seed)
        if len(responses) != len(group) * cfg.group_size:
            raise ValueError("rollout count mismatch")
        timings.append(dict(engine.last))
        inputs = []
        for i, response in enumerate(responses):
            index = i // cfg.group_size
            inputs.append((group[index], decode_text(tok, response), diagnostics(prompts[index], response)))
        results = pool.verify_many(inputs)
        for i, task in enumerate(group):
            start = i * cfg.group_size
            batch = [Sample(prompts[i], responses[j], results[j].reward, results[j].status, task.kind, inputs[j][2])
                     for j in range(start, start + cfg.group_size)]
            attempted.extend(batch)
            if len({s.reward for s in batch}) > 1:
                samples.extend(batch)
    if not attempted:
        raise RuntimeError("empty rollout pool")
    n = len(attempted)
    report = dict(pass_rate=sum(s.reward for s in attempted) / n,
                  zero_var_groups_frac=1 - len(samples) / n, sampled_groups=n // cfg.group_size,
                  sampled_tokens=sum(len(s.response) for s in attempted),
                  mean_resp_len=sum(len(s.response) for s in attempted) / n,
                  eos_rate=sum(s.stats["eos"] for s in attempted) / n,
                  distinct_4=sum(s.stats["distinct_4"] for s in attempted) / n,
                  echo_4=sum(s.stats["echo_4"] for s in attempted) / n,
                  verdicts=dict(Counter(s.status for s in attempted)), rollout=timings)
    for kind in ("math", "code"):
        group = [s for s in attempted if s.kind == kind]
        report[kind] = dict(n=len(group), passed=sum(s.reward == 1 for s in group))
    return samples, report


def save_checkpoint(work, mirror, policy, optimizer, tokenizer, cfg, identity, step, cycle, tokens):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    meta = dict(policy.export_meta)
    meta.update(stage="rlvr", step=step, tokens=tokens, rlvr=identity, optimizer="adamw")
    kt.atomic_file(work / "tokenizer.json", lambda f: f.write(Path(tokenizer).read_bytes()))
    if kt.sha_file(work / "tokenizer.json") != meta["tokenizer_sha256"]:
        raise ValueError("tokenizer drift during training")
    kt.export(work / "model_bf16.pt", policy, meta, policy.frequency)
    kt.atomic(work / "latest.pt", dict(format=km.FORMAT, kind="rlvr-training", model=policy.state_dict(),
              config=asdict(policy.c), meta=meta, step=step, cycle=cycle, tokens=tokens, identity=identity,
              settings=asdict(cfg), opt=optimizer.state_dict(), rng=kt.capture_rng(policy),
              frequency=policy.frequency.cpu()))
    record = kt.sync_snapshot(work, mirror, step, tokens, final=True)
    kt.save_json(work / "checkpoint.json", record)
    return record


def resume_checkpoint(path, policy, optimizer, cfg, identity):
    kt.verify_snapshot(Path(path))
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state["format"] != km.FORMAT or state["kind"] != "rlvr-training"
            or km.Config(**state["config"]) != policy.c or state["identity"] != identity
            or state["settings"] != asdict(cfg)):
        raise ValueError("incompatible reference, task pool, model or RLVR configuration")
    policy.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["opt"])
    kt.restore_rng(policy, state["rng"])
    return state["step"], state["cycle"], state["tokens"]


def train(policy, reference, tok, tasks, engine, pool, cfg: Settings, work, mirror,
          tokenizer, identity, *, resume=None):
    cfg.validate()
    work, mirror = Path(work), Path(mirror)
    work.mkdir(parents=True, exist_ok=True)
    optimizer = make_optimizer(policy, cfg)
    step = cycle = tokens = empty = 0
    if resume:
        step, cycle, tokens = resume_checkpoint(resume, policy, optimizer, cfg, identity)
    if step >= cfg.steps:
        raise ValueError("resume checkpoint has already finished")
    while step < cfg.steps:
        start = time.perf_counter()
        samples, stats = collect_rollouts(policy, tok, tasks, engine, pool, cfg, cycle)
        cycle += 1
        updated = optimize(policy, reference, optimizer, samples, cfg, step + 1)
        if updated["skipped"]:
            empty += 1
        else:
            step += 1
            empty = 0
            tokens += updated["response_tokens"]
        report = dict(stage="train", step=step, cycle=cycle, tokens=tokens, seconds=time.perf_counter() - start,
                      **stats, **updated)
        with (work / "metrics.jsonl").open("a", encoding="utf8") as log:
            log.write(json.dumps(report, allow_nan=False) + "\n")
        kt.save_json(work / "progress.json", report)
        print(json.dumps(report, allow_nan=False), flush=True)
        if empty >= cfg.max_empty:
            raise RuntimeError("no learnable groups across consecutive cycles, inspect EOS and pass rates")
        if not empty and (step % cfg.checkpoint_every == 0 or step == cfg.steps):
            save_checkpoint(work, mirror, policy, optimizer, tokenizer, cfg, identity, step, cycle, tokens)
            kt.atomic_file(mirror / "metrics.jsonl", lambda f: f.write((work / "metrics.jsonl").read_bytes()))
    return dict(steps=step, cycles=cycle, response_tokens=tokens)
