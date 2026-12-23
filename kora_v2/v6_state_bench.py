"""StateBench-Mini. Programs are generated as text and evaluated by construction."""
from __future__ import annotations

from dataclasses import dataclass
import random

import torch

from v6_core import BOS, full_probs
from v6_eval import amp

TASKS = ("parity", "multi_flag", "S3", "S5", "python_swap", "pointer")


@dataclass(frozen=True)
class Case:
    task: str
    prefix: tuple
    tail: tuple
    label: int
    choices: tuple
    swaps: tuple = ()
    table: tuple = ()


def encode(tok, text):
    return tuple(tok.encode(text).ids)


def digit(tok, n):
    ids = encode(tok, str(n))
    if len(ids) != 1 or ids[0] == BOS:
        raise ValueError("StateBench requires isolated BPE digits")
    return ids[0]


def permute(rng, size, steps):
    registers = list(range(size))
    ops = []
    for _ in range(steps):
        a, b = rng.sample(range(size), 2)
        registers[a], registers[b] = registers[b], registers[a]
        ops.append((a, b))
    return registers, tuple(ops)


def render_swaps(names, ops):
    lines = [", ".join(names) + " = " + ", ".join(map(str, range(len(names))))]
    for a, b in ops:
        x, y = names[a], names[b]
        lines.append(f"{x}, {y} = {y}, {x}")
    return "\n".join(lines)+"\n"


def example(task, tok, rng, steps):
    if task not in TASKS[:-1]:
        raise ValueError("invalid single-window task")
    if task in ("parity", "multi_flag"):
        n = 1 if task == "parity" else 4
        flags = [0] * n
        names = [f"f{i}" for i in range(n)]
        lines = [f"{name} = 0" for name in names]
        for _ in range(steps):
            i, bit = rng.randrange(n), rng.randrange(2)
            flags[i] ^= bit
            lines.append(f"{names[i]} ^= {bit}")
        j = rng.randrange(n)
        text = "\n".join(lines) + f"\nprint({names[j]})"
        answer, options = flags[j], range(2)
    else:
        n = 3 if task == "S3" else 5
        registers, ops = permute(rng, n, steps)
        j = rng.randrange(n)
        if task == "python_swap":
            names = tuple("abcde")
            text = render_swaps(names, ops) + f"print({names[j]})"
        else:
            text = "p = list(range(" + str(n) + "))\n"
            text += "".join(f"p[{a}], p[{b}] = p[{b}], p[{a}]\n" for a, b in ops)
            text += f"print(p[{j}])"
        answer, options = registers[j], range(n)
    return Case(task, (), (BOS,) + encode(tok, text+"\n# output: "), digit(tok, answer),
                tuple(digit(tok, i) for i in options))


def pointer_pair(tok, rng, context, steps):
    """A fresh codebook first appears inside the identical last C tokens."""
    if steps < 1:
        raise ValueError("at least one swap is needed")
    a, left = permute(rng, 5, steps)
    b, right = permute(rng, 5, steps)
    while a[0] == b[0]:
        b, right = permute(rng, 5, steps)
    table = tuple(rng.sample(range(5, 10), 5))
    codes = "codes = {" + ", ".join(f"{i}: {v}" for i, v in enumerate(table)) + "}"
    query = encode(tok, codes + "\nprint(codes[p0])\n# output: ")
    if len(query) > context:
        raise ValueError("codebook and question must fit the shared window")
    # Padding is part of the actual token stream, never BOS or an attention mask.
    filler = encode(tok, "# unrelated computation\n")
    gap = context - len(query)
    tail = (filler * (gap//len(filler)+1))[:gap] + query
    choices = tuple(digit(tok, i) for i in range(5, 10))
    names = tuple(f"p{i}" for i in range(5))
    def make(registers, ops):
        prefix = (BOS,) + encode(tok, render_swaps(names, ops))
        return Case("pointer", prefix, tail, digit(tok, table[registers[0]]), choices, ops, table)
    return make(a, left), make(b, right)


def cases(task, tok, seed, count, context, held_out):
    rng = random.Random(seed)
    interval = (12, 20) if held_out else (3, 9)
    rows = []
    if task == "pointer":
        if count % 2:
            raise ValueError("pointer examples must be paired")
        for _ in range(count//2):
            rows.extend(pointer_pair(tok, rng, context, rng.randint(*interval)))
    else:
        rows = [example(task, tok, rng, rng.randint(*interval)) for _ in range(count)]
    return rows


def stack_rows(rows, field, dev):
    seqs = [getattr(row, field) for row in rows]
    width = max(map(len, seqs))
    return torch.tensor([(BOS,)*(width-len(seq)) + seq for seq in seqs], device=dev, dtype=torch.long)


def encode_prefix(m, rows, dev):
    if not rows[0].prefix or m.delta is None:
        return None
    ids = stack_rows(rows, "prefix", dev)
    state = None
    for part in ids.split(m.c.context, 1):
        _, info = m.features(part, state=state)
        state = info["state"]
    return state


def last_distribution(m, tail, state):
    # No decoder cache object is passed. Only S can convey information about the prefix.
    if tail.shape[1] > m.c.context:
        raise ValueError("ordinary probe must fit C")
    h, info = m.features(tail, state=state)
    p = info["pointer"]
    last = {key: (value[:, -1:] if key != "src" and value.ndim >= 2 else value)
            for key, value in p.items()}
    return full_probs(m.head(h[:, -1:]), last).squeeze(1)


def predictions(probs, rows):
    choices = torch.tensor([case.choices for case in rows], device=probs.device)
    return choices.gather(1, probs.gather(1, choices).argmax(-1, keepdim=True)).squeeze(1)


@torch.inference_mode()
def measure(m, tok, dev, seed, examples, batch=8):
    """Compare exact donor logits, argmax switching and correctness separately."""
    if examples < 2 or examples % 2 or batch < 2:
        raise ValueError("expected an even sample count and a batch of at least two")
    m.eval()
    result = {}
    batch -= batch % 2
    for index, task in enumerate(TASKS):
        dataset = cases(task, tok, seed + 313*index, examples, m.c.context, True)
        correct = free = nll = flips = donor = paired = swap_correct = 0
        changed = max_error = reset_error = effect = 0.
        for off in range(0, examples, batch):
            rows = dataset[off:off+batch]
            tail = stack_rows(rows, "tail", dev)
            labels = torch.tensor([case.label for case in rows], device=dev)
            with amp(dev):
                state = encode_prefix(m, rows, dev)
                probs = last_distribution(m, tail, state)
            pred = predictions(probs, rows)
            correct += int((pred == labels).sum())
            free += int((probs.argmax(-1) == labels).sum())
            nll -= float(probs.gather(1, labels[:, None]).clamp_min(1e-38).log().sum())
            if task == "pointer":
                pair = torch.arange(len(rows), device=dev) ^ 1
                if (not torch.equal(tail, tail[pair]) or tail.size(1) != m.c.context
                        or (labels == labels[pair]).any() or (tail == BOS).any()):
                    raise AssertionError("invalid counterfactual pair")
                with amp(dev):
                    swapped = last_distribution(m, tail, None if state is None else state[pair])
                    reset = last_distribution(m, tail, None)
                switched = predictions(swapped, rows)
                max_error = max(max_error, float((swapped - probs[pair]).abs().max()))
                reset_error = max(reset_error, float((reset - reset[pair]).abs().max()))
                effect += float((swapped - probs).abs().sum()/2)
                changed += int(((swapped - probs).abs().amax(-1) > 0).sum())
                flips += int((pred != switched).sum())
                donor += int((switched == pred[pair]).sum())
                swap_correct += int((switched == labels[pair]).sum())
                paired += int(((pred == labels) & (switched == labels[pair])).sum())
        metrics = dict(n=examples, accuracy=correct/examples, free_accuracy=free/examples, nll=nll/examples)
        if task == "pointer":
            metrics.update(context=m.c.context, pairs=examples//2, flip_rate=flips/examples,
                           donor_agreement=donor/examples, donor_accuracy=swap_correct/examples,
                           both_correct_and_switched=paired/examples, max_donor_error=max_error,
                           max_reset_difference=reset_error, changed_distribution=changed/examples,
                           mean_swap_tv=effect/examples, has_state=m.delta is not None)
        result[task] = metrics
    return result


def probe(m, tok, dev, *, seed=4829, steps=96, examples=48, batch=8, progress=None):
    """Short supervised phase using the next-token likelihood on answer positions only.

    Evaluation uses longer held-out programs. For the pointer task, allow gradients
    to reach the prefix through S. All models see the same programs in the same order.
    """
    if steps < 1 or batch < 2:
        raise ValueError("probe needs positive updates and at least one pair")
    batch -= batch % 2
    eval_seed = seed + 300_000
    before = measure(m, tok, dev, eval_seed, examples, batch)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=5e-5, betas=(.9, .95), weight_decay=.01,
                            fused=dev.type == "cuda")
    losses = []
    for step in range(steps):
        task = TASKS[step % len(TASKS)]
        rows = cases(task, tok, seed + 40_000 + step, batch, m.c.context, False)
        tail = stack_rows(rows, "tail", dev)
        labels = torch.tensor([row.label for row in rows], device=dev)
        opt.zero_grad(set_to_none=True)
        with amp(dev):
            s = encode_prefix(m, rows, dev)
            p = last_distribution(m, tail, s)
            loss = -p.gather(1, labels[:, None]).clamp_min(1e-38).log().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        if progress is not None and (step+1) % 12 == 0:
            progress(step+1, losses[-1])
    opt.zero_grad(set_to_none=True)
    del opt
    after = measure(m, tok, dev, eval_seed, examples, batch)
    return dict(before=before, after=after, train_steps=steps, train_nll=losses,
                train_operations=[3, 9], test_operations=[12, 20], batch=batch,
                optimizer="AdamW", eval_seed=eval_seed)

