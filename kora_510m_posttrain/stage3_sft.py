"""Stage 3. Assistant-only ChatML SFT on complete BOS-isolated packed documents."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass

from posttrain_common import (BOS, IGNORE, Run, Update, autocast_ctx, check_args, load_policy,
                              sha256_file, train_args)
import torch

from dataset_manifest import Codec, conversation, prompt_text, training_data


@dataclass
class Packed:
    x: torch.Tensor
    labels: torch.Tensor
    mask: torch.Tensor
    lengths: torch.Tensor

    def to(self, device):
        return Packed(*(t.to(device) for t in (self.x, self.labels, self.mask, self.lengths)))


def messages_for(row):
    if "messages" in row:
        return row["messages"]
    answer = next((row[k] for k in ("response", "solution", "answer", "code") if row.get(k)), None)
    if not isinstance(answer, str):
        raise ValueError("SFT needs messages or a prompt and answer")
    messages = [dict(role="user", content=prompt_text(row)), dict(role="assistant", content=answer)]
    if row.get("system"):
        messages.insert(0, dict(role="system", content=row["system"]))
    return messages


def pack_conversations(codec, rows, context):
    """Shift each document independently. A later BOS is never a loss target."""
    if context < 2:
        raise ValueError("Sequence length must be at least two")
    x, y, mask, lengths = [], [], [], []

    def flush():
        pad = context - len(x)
        return Packed(torch.tensor(x + [BOS] * pad, dtype=torch.long),
                      torch.tensor(y + [IGNORE] * pad, dtype=torch.long),
                      torch.tensor(mask + [False] * pad, dtype=torch.bool),
                      torch.tensor(lengths + [1] * pad, dtype=torch.int32))

    for row in rows:
        ids, supervised = conversation(codec, messages_for(row))
        n = len(ids) - 1
        if n > context:
            raise ValueError("A conversation exceeds the context. Split it at complete turns first.")
        if len(x) + n > context:
            yield flush()
            x, y, mask, lengths = [], [], [], []
        x.extend(ids[:-1])
        y.extend(ids[1:])
        mask.extend(supervised[1:])
        lengths.extend([n] * n)
    if x:
        yield flush()


def stack_packs(packs):
    return Packed(*(torch.stack([getattr(p, name) for p in packs])
                    for name in ("x", "labels", "mask", "lengths")))


@contextmanager
def neftune(model, pack, alpha):
    """Normalize noise by each document's own length, independent of other documents."""
    if not alpha:
        yield
        return

    def add_noise(module, inputs, embedding):
        scale = alpha / (pack.lengths.float() * embedding.size(-1)).sqrt()
        noise = torch.empty_like(embedding).uniform_(-1., 1.)
        return embedding + noise * (scale * pack.x.ne(BOS))[..., None]

    handle = model.emb.register_forward_hook(add_noise)
    try:
        yield
    finally:
        handle.remove()


def configure(policy):
    model = policy.model.train().requires_grad_(True)
    # The sampler and teacher both use the same deterministic pointer and static tables.
    model.memory.eval()
    model.pointer.eval()
    policy.freeze_drafts()


def assistant_loss(model, pack, *, alpha=0., anchor=.12, precision="fp32"):
    if (pack.x.shape != pack.labels.shape or pack.x.shape != pack.mask.shape
            or pack.x.ndim != 2 or not bool(pack.mask.any())
            or not bool(pack.x[:, 0].eq(BOS).all())):
        raise ValueError("Invalid packed batch")
    # Apply the mask before the pointer sees any label, including ignored padding.
    y = pack.labels.masked_fill(~pack.mask, IGNORE)
    if not bool(((y[pack.mask] > BOS) & (y[pack.mask] < model.c.vocab)).all()):
        raise ValueError("Invalid supervised target")
    with autocast_ctx(pack.x.device, precision):
        with neftune(model, pack, alpha):
            h, info = model.features(pack.x, pack.mask)
        info.pop("draft_hidden", None)
        pointer = model.pointer(h, pack.x, info["prev2"], info["prev"], info["docs"], y)
        ce = model.ce(h, model.emb.weight, y, pointer, anchor_weight=anchor, z_loss=0.)
    return ce["loss"].float(), dict(moe_counts=info["moe_counts"], sem_counts=info["sem_counts"],
                                    mix_nll=ce["mix"], base_nll=ce["base"], gate=ce["lam"])


def load_guard(counts, limit):
    total = counts.sum(-1, keepdim=True)
    ratio = counts * counts.size(-1) / total.clamp_min(1.)
    # Avoid mistaking a short sequence with too few observations for router collapse.
    if not bool(ratio.isfinite().all()) or bool(((total >= counts.size(-1) * 16) & (ratio > limit)).any()):
        raise FloatingPointError("MoE load imbalance exceeds guard")
    return float(ratio.max())


def parser():
    p = train_args("stage3", lr=5e-5, steps=4096)
    p.add_argument("--context", type=int, default=0, help="Defaults to the checkpoint context")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--freeze-router-bias", action="store_true")
    p.add_argument("--max-load-ratio", type=float, default=8.)
    p.add_argument("--neftune", type=float, default=0.)
    p.add_argument("--base-anchor", type=float, default=.12)
    return p


def train(args):
    started = time.monotonic()
    check_args(args)
    policy = load_policy(args.init, args.device, tokenizer_sha256=sha256_file(args.tokenizer),
                         blackwell_triton=args.blackwell_triton,
                         checkpoint_blocks=args.checkpoint_blocks, precision=args.precision)
    model = policy.model
    codec = Codec(args.tokenizer, model.c, mini=args.mini_fixtures)
    sets, report = training_data(args)
    context = args.context or model.c.context
    if (not 2 <= context <= model.c.context or min(args.batch, args.accumulate) < 1
            or not 0 <= args.neftune <= 20 or not 0 <= args.base_anchor <= 1
            or not 1 <= args.max_load_ratio <= 100):
        raise ValueError("Invalid SFT settings")
    packs = list(pack_conversations(codec, sets["train"], context))
    report.update(packed_sequences=len(packs), supervised_targets=sum(int(p.mask.sum()) for p in packs))
    configure(policy)
    opt = Update(policy, args.steps, args.lr, args.weight_decay, max_norm=args.max_grad_norm)
    run = Run(args, policy, opt, report, started=started)
    size = args.batch * args.accumulate
    while run.remaining():
        opt.zero()
        group = [packs[(run.cursor + i) % len(packs)] for i in range(size)]
        targets = sum(int(p.mask.sum()) for p in group)
        total = mix = gate = 0.
        moe = sem = None
        for start in range(0, size, args.batch):
            pack = stack_packs(group[start:start + args.batch]).to(args.device)
            loss, terms = assistant_loss(model, pack, alpha=args.neftune, anchor=args.base_anchor,
                                         precision=policy.precision)
            weighted = loss * (int(pack.mask.sum()) / targets)
            weighted.backward()
            total += float(weighted.detach())
            mix += float(terms["mix_nll"][pack.mask].sum()) / targets
            gate += float(terms["gate"][pack.mask].sum()) / targets
            moe = terms["moe_counts"] if moe is None else moe + terms["moe_counts"]
            sem = terms["sem_counts"] if sem is None else sem + terms["sem_counts"]
        peak = load_guard(moe, args.max_load_ratio)
        norm = opt.commit(total)
        if not args.freeze_router_bias:
            model.commit_usage(moe, sem, rate=0.005)
        run.record(dict(loss=total, mix_nll=mix, targets=targets, pointer_gate=gate,
                        grad_norm=norm, peak_expert_load=peak), size)
    return run.finish()


if __name__ == "__main__":
    if not train(parser().parse_args())["complete"]:
        raise SystemExit("SFT stopped at a checkpoint before reaching its update horizon")
