"""Stage 2. One verified proposal per pending token, with a frozen or KL-anchored target."""

from __future__ import annotations

import copy
import time
from pathlib import Path

from posttrain_common import (BOS, END, EOS, IGNORE, Run, Update, autocast_ctx, check_args,
                              load_policy, sha256_file, train_args)
import torch
import torch.nn.functional as F

from dataset_manifest import Codec, conversation, prompt_ids, training_data
from policy_math import PointerRows, acceptance, kl_div, target_rows


def configure(policy, freeze_base):
    model = policy.model.eval().requires_grad_(not freeze_base)
    if model.mtp is not None:
        model.mtp.requires_grad_(False)
    policy.attach().train_draft()
    return None if freeze_base else copy.deepcopy(model).eval().requires_grad_(False)


def window(codec, row, context, device):
    if "messages" in row:
        ids, mask = conversation(codec, row["messages"])
        if len(ids) - 1 > context:
            raise ValueError("Split long documents before training to avoid partial responses")
        seq = torch.tensor([ids], dtype=torch.long, device=device)
        keep = torch.tensor([mask[1:]], dtype=torch.bool, device=device)
        x = seq[:, :-1]
        y = seq[:, 1:].masked_fill(~keep, IGNORE)
        return x, y
    if "response" in row:
        prefix = prompt_ids(codec, row)
        response = codec.encode(row["response"])
        start = len(prefix) - 1
        ids = prefix + response + [END]
    elif "text" in row:
        if row.get("kind") in ("python", "math") or "tests" in row or "test_list" in row:
            raise ValueError("Refusing prompt-only RLVR row without a response in Stage 2")
        ids = [BOS] + codec.encode(row["text"]) + [EOS]
        start = 0
    else:
        raise ValueError("Expected text, messages, or a prompt and response")
    if len(ids) - 1 > context:
        raise ValueError("Split long documents before training to avoid partial responses")
    seq = torch.tensor([ids], dtype=torch.long, device=device)
    x, y = seq[:, :-1], seq[:, 1:].clone()
    y[:, :start] = IGNORE
    return x, y


def eligible(x, y, info=None):
    """Neither an inserted role nor a document delimiter is a sampled draft anchor."""
    valid = (x > END) & (y > END)
    if info is not None:
        valid &= info["rel"] > 0
    else:
        valid[:, 0] = False
    return valid


def stage2_loss(policy, x, y, *, reference=None, lambda_mtp=.30, beta_kl=.02,
                distill=.25, max_anchors=128, greedy=False, chunk=64):
    """L_base + lambda_mtp L_mtp + beta_kl KL(p_base || p_ref).

    The target always includes DualCopyDoc. KL to the reference covers every
    valid target. Proposal supervision can subsample eligible anchors uniformly.
    """
    model, flash = policy.model, policy.flash
    if model.training or (reference is None and any(p.requires_grad for p in model.parameters())):
        raise ValueError("Use a deterministic target and pin the joint reference")
    y = y.masked_fill(y == BOS, IGNORE)
    valid = y >= 0
    precision = getattr(policy, "precision", "fp32")
    with autocast_ctx(x.device, precision):
        h, info = model.features(x, valid, taps=True)
        pointer = model.pointer(h, x, info["prev2"], info["prev"], info["docs"], y)
        base = model.ce(h, model.emb.weight, y, pointer, anchor_weight=0., z_loss=0.)["loss"]
    base = base.float()
    positions = eligible(x, y, info).nonzero()
    if not len(positions):
        raise ValueError("No valid pending-token anchors")
    if max_anchors and len(positions) > max_anchors:
        positions = positions[torch.randperm(len(positions), device=x.device)[:max_anchors]]
    with autocast_ctx(x.device, precision):
        projected = flash.project(info["taps"], info["rel"])
    draft_sum = h.new_zeros((), dtype=torch.float32)
    need_teacher = distill > 0 and not greedy
    teacher = PointerRows(model, x, h, info) if need_teacher or reference is not None else None
    for part in positions.split(chunk):
        rows, cols = part.unbind(1)
        with autocast_ctx(x.device, precision):
            draft_logits = flash(model.emb.weight, x, info, rows, cols, projected=projected)
        logq = draft_logits.float().log_softmax(-1)
        nll = F.nll_loss(logq, y[rows, cols], reduction="sum")
        if need_teacher:
            with torch.no_grad():
                logp = teacher.logp(cols)[rows, torch.arange(len(cols), device=x.device)]
            nll = (1 - distill) * nll + distill * kl_div(logp, logq).sum()
        draft_sum = draft_sum + nll
    draft = draft_sum / len(positions)
    kl = h.new_zeros((), dtype=torch.float32)
    if reference is not None and beta_kl:
        with torch.no_grad(), autocast_ctx(x.device, precision):
            ref = target_rows(reference, x)
        for cols in valid.any(0).nonzero().flatten().split(chunk):
            with torch.no_grad():
                ref_logp = ref.logp(cols)
            kl = kl + kl_div(teacher.logp(cols), ref_logp)[valid[:, cols]].sum()
        kl = kl / valid.sum().clamp_min(1)
    loss = base + lambda_mtp * draft + beta_kl * kl
    return loss, dict(base_nll=float(base.detach()), mtp_loss=float(draft.detach()),
                      kl_div=float(kl.detach()), anchors=len(positions), targets=int(valid.sum()))


@torch.no_grad()
def acceptance_totals(policy, x, y, chunk=64):
    if policy.flash is None:
        raise ValueError("No KoraFlash sidecar")
    model, flash = policy.model.eval(), policy.flash
    precision = getattr(policy, "precision", "fp32")
    with autocast_ctx(x.device, precision):
        h, info = model.features(x, taps=True)
        projected = flash.project(info["taps"], info["rel"])
    target = PointerRows(model, x, h, info)
    counts, matches, overlap = 0, 0, 0.
    for part in eligible(x, y, info).nonzero().split(chunk):
        if not len(part):
            continue
        rows, cols = part.unbind(1)
        with autocast_ctx(x.device, precision):
            draft_logits = flash(model.emb.weight, x, info, rows, cols, projected=projected)
        logq = draft_logits.float().log_softmax(-1)
        logp = target.logp(cols)[rows, torch.arange(len(cols), device=x.device)]
        agree, mass = acceptance(logp, logq)
        counts += len(part)
        matches += int(agree.sum())
        overlap += float(mass.sum())
    return counts, matches, overlap


def summarize_acceptance(totals):
    n, greedy, spec = map(sum, zip(*totals, strict=True))
    if not n:
        raise ValueError("No held-out proposal opportunities")
    return dict(anchors=n, greedy_matches=greedy, p_accept_greedy=greedy / n,
                p_accept_spec=spec / n, proposals=1, policy="full_vocabulary_T1")


def parser():
    p = train_args("stage2", lr=1e-5, steps=2048)
    p.set_defaults(save_every=256)
    p.add_argument("--validation", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--freeze-base", action="store_true", default=True)
    mode.add_argument("--joint", action="store_false", dest="freeze_base")
    p.add_argument("--lambda-mtp", type=float, default=.30)
    p.add_argument("--beta-kl", type=float, default=.02)
    p.add_argument("--draft-lr", type=float, default=3e-4)
    p.add_argument("--distill", type=float, default=.25)
    p.add_argument("--max-anchors", type=int, default=128, help="Zero uses all valid anchors")
    p.add_argument("--windows", type=int, default=1, help="Teacher windows per optimizer step")
    return p


def train(args):
    started = time.monotonic()
    check_args(args)
    if (args.windows < 1 or args.max_anchors < 0 or not 0 <= args.distill <= 1
            or not 0 < args.lambda_mtp <= 10 or not 0 <= args.beta_kl <= 10
            or (not args.freeze_base and args.beta_kl == 0)):
        raise ValueError("Invalid MTP objective or missing joint KL anchor")
    policy = load_policy(args.init, args.device, tokenizer_sha256=sha256_file(args.tokenizer),
                         blackwell_triton=args.blackwell_triton,
                         checkpoint_blocks=args.checkpoint_blocks, precision=args.precision)
    codec = Codec(args.tokenizer, policy.model.c, mini=args.mini_fixtures)
    sets, report = training_data(args, validation=args.validation)
    reference = configure(policy, args.freeze_base)
    opt = Update(policy, args.steps, args.lr, args.weight_decay, draft_lr=args.draft_lr,
                 max_norm=args.max_grad_norm)
    run = Run(args, policy, opt, report, started=started)
    rows = sets["train"]

    def tensors(row):
        return window(codec, row, policy.model.c.context, args.device)

    while run.remaining():
        opt.zero()
        items = [rows[(run.cursor + i) % len(rows)] for i in range(args.windows)]
        batches = [tensors(row) for row in items]
        counts = [int(y.ge(0).sum()) for x, y in batches]
        anchors = [int(eligible(x, y).sum()) for x, y in batches]
        if args.max_anchors:
            anchors = [min(n, args.max_anchors) for n in anchors]
        if not all(anchors):
            raise ValueError("Every training window needs at least one valid anchor")
        stats = dict(base_nll=0., mtp_loss=0., kl_div=0., targets=sum(counts), anchors=sum(anchors))
        total = 0.
        for i, (x, y) in enumerate(batches):
            base_scale = counts[i] / sum(counts)
            draft_scale = anchors[i] / sum(anchors)
            loss, terms = stage2_loss(
                policy, x, y, reference=reference, lambda_mtp=args.lambda_mtp * draft_scale / base_scale,
                beta_kl=args.beta_kl, distill=args.distill, max_anchors=args.max_anchors,
                greedy=items[i].get("sampler") == "greedy")
            (loss * base_scale).backward()
            total += float(loss.detach()) * base_scale
            for key in ("base_nll", "mtp_loss", "kl_div"):
                stats[key] += terms[key] * (draft_scale if key == "mtp_loss" else base_scale)
        norm = opt.commit(total)
        run.record(dict(loss=total, grad_norm=norm, **stats), len(items))
    val = None
    if run.step == args.steps:
        policy.bind_flash()
        val = summarize_acceptance([acceptance_totals(policy, *tensors(row)) for row in sets["validation"]])
    return run.finish(val)


if __name__ == "__main__":
    if not train(parser().parse_args())["complete"]:
        raise SystemExit("MTP stopped at a checkpoint before reaching its update horizon")
