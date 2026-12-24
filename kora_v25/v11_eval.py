"""Paired document BPB, frozen guards, downstream likelihoods and draft diagnostics."""

from __future__ import annotations

import math
import re
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

import v11_bayes_guard as bayes
from v11_contract import NAMES
from v11_core import _SINGLE, BOS, V, apply_confidence, mix_nll
from v11_data import DRAWS, MIX, SEED, repeats


def amp(dev):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()


def aggregate(bits, nb):
    return float(bits / nb) if nb > 0 else None


def weighted(domains, key):
    if any(domains[k][key] is None for k in MIX):
        return None
    return sum(domains[k][key] * weight / 100 for k, weight in MIX.items())


def bootstrap(models, n=DRAWS):
    """Paired document resampling within each stratum. Keep Wiki outside the weighted mix."""
    names = [name for name in NAMES if name in models]
    if not names or len(names) != len(models) or n <= 0:
        raise ValueError("invalid bootstrap inputs")
    rng = np.random.default_rng(SEED)
    result = {}
    for k in (*MIX, "wiki"):
        matrix = np.asarray(
            [models[name]["domains"][k]["by_document"] for name in names], np.float64
        )
        if not np.all(matrix[:, :, 1::2] == matrix[:1, :, 1::2]):
            raise ValueError("non-paired byte denominators")
        count = matrix.shape[1]
        sums = []
        for j in range(0, n, 128):
            ids = rng.integers(count, size=(min(128, n - j), count))
            sums.append(matrix[:, ids, :].sum(2))
        sim, base = np.concatenate(sums, axis=1), matrix.sum(1)
        result[k] = {}
        for col, key in ((0, "bpb"), (2, "rare_bpb")):
            if base[0, col + 1] == 0:
                continue
            ok = sim[0, :, col + 1] > 0
            trials = np.full((len(names), n), np.nan)
            trials[:, ok] = sim[:, ok, col] / sim[:, ok, col + 1]
            result[k][key] = (base[:, col] / base[:, col + 1], trials)
    result["weighted"] = {}
    for key in ("bpb", "rare_bpb"):
        if all(key in result[k] for k in MIX):
            result["weighted"][key] = tuple(
                sum(result[k][key][j] * w / 100 for k, w in MIX.items()) for j in (0, 1)
            )
    contrasts = {}
    for i, name in enumerate(names):
        for j, reference in enumerate(names[:i]):
            contrasts[name + "_minus_" + reference.split("_")[0]] = {i: 1.0, j: -1.0}
    comparisons = {}
    for label, coeff in contrasts.items():
        domains = {}
        for domain, metrics in result.items():
            row = {}
            for key, (raw, trials) in metrics.items():
                delta = sum(trials[i] * w for i, w in coeff.items())
                delta = delta[np.isfinite(delta)]
                row[key] = dict(
                    delta=float(sum(raw[i] * w for i, w in coeff.items())),
                    valid_draws=len(delta),
                    ci95=np.quantile(delta, [0.025, 0.975]).tolist() if len(delta) else None,
                )
            domains[domain] = row
        comparisons[label] = domains
    return dict(draws=n, seed=SEED, unit="document", strata=[*MIX, "wiki"], comparisons=comparisons)


def build_tasks(tok, bench):
    """Encode prompts and continuation separately. No generation or execution of code."""

    def clean(s):
        return " ".join(re.sub(r"\[.*?\]", "", s.strip().replace(" [title] ", ". ")).split())

    tasks = {}
    for key, rows in bench.items():
        items = []
        for r in rows:
            label = 0
            if key == "arc":
                prompt = "Question: " + r["question"] + "\nAnswer:"
                opts = r["choices"]["text"]
                label = r["choices"]["label"].index(r["answerKey"])
            elif key == "hella":
                prompt = clean(
                    r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize()
                )
                opts = list(map(clean, r["endings"]))
                label = int(r["label"])
            elif key == "piqa":
                prompt = "Question: " + r["goal"] + "\nAnswer:"
                opts = [r["sol1"], r["sol2"]]
                label = int(r["label"])
            elif key == "lambada":
                prompt, word = r["text"].rstrip().rsplit(" ", 1)
                opts = [word]
            elif key == "human":
                prompt = r["prompt"]
                opts = [r["canonical_solution"]]
            elif key == "mbpp":
                prompt = "# " + r["text"].replace("\n", "\n# ") + "\n"
                opts = [r["code"]]
            else:
                raise ValueError(key)
            assert 0 <= label < len(opts)
            targets = [o if key in ("human", "mbpp") else " " + o for o in opts]
            items.append(
                ([V, *tok.encode(prompt).ids], [tok.encode(o).ids for o in targets], targets, label)
            )
        tasks[key] = items
    return tasks


@torch.inference_mode()
def benchmark(m, key, items, dev, bs=16):
    m.eval()
    chunks = []
    scores = [np.zeros(len(tgt)) for _, tgt, _, _ in items]
    exact = np.ones(len(items), bool)
    xray = key in ("arc", "hella")
    base_scores = [np.zeros_like(s) for s in scores] if xray else None
    c = m.c.context
    for i, (prompt, tgt, _, _) in enumerate(items):
        for j, ids in enumerate(tgt):
            assert ids
            for off in range(0, len(ids), c // 2):
                part = ids[off : off + c // 2]
                left = (prompt + ids[:off])[-(c + 1 - len(part)) :]
                chunks.append((left + part[:-1], part, i, j))
    chunks.sort(key=lambda r: len(r[0]))
    for lo in range(0, len(chunks), bs):
        group = chunks[lo : lo + bs]
        x = np.full((len(group), len(group[-1][0])), V, np.int64)
        y = np.full_like(x, -100)
        for b, (seq, part, _, _) in enumerate(group):
            x[b, : len(seq)] = seq
            y[b, len(seq) - len(part) : len(seq)] = part
        y = torch.as_tensor(y, device=dev)
        with amp(dev):
            h, info = m.features(torch.as_tensor(x, device=dev), isolated=_SINGLE)
            loss, greedy, base_loss = continuation_scores(
                m, h, info, y, key == "lambada", with_base=True
            )
        if xray:
            base_loss = base_loss.cpu().numpy()
        nll = loss.cpu().numpy()
        if greedy is not None:
            greedy = greedy.cpu().numpy()
        off = 0
        for _, part, i, j in group:
            end = off + len(part)
            scores[i][j] += nll[off:end].sum(dtype=np.float64)
            if xray:
                base_scores[i][j] += base_loss[off:end].sum(dtype=np.float64)
            if greedy is not None:
                exact[i] &= greedy[off:end].all()
            off = end
        del h, info, loss
    if key == "lambada":
        return dict(n=len(items), exact=float(exact.mean()))
    if key in ("human", "mbpp"):
        nb = sum(len(r[2][0].encode()) for r in items)
        return dict(n=len(items), bytes=nb, bpb=float(sum(s[0] for s in scores) / math.log(2) / nb))

    def grade(values):
        correct, norm_correct = [], []
        for s, (_, _, opts, label) in zip(values, items, strict=True):
            correct.append(int(s.argmin() == label))
            norm_correct.append(int((s / [max(1, len(o) - 1) for o in opts]).argmin() == label))
        return dict(acc=float(np.mean(correct)), acc_norm=float(np.mean(norm_correct))), (
            correct,
            norm_correct,
        )

    mix, correct = grade(scores)
    result = dict(n=len(items), **mix)
    if xray:
        base, bcorrect = grade(base_scores)
        result.update(mix=mix, base_only=base, flips={}, paired_correct={})
        for metric, live, plain in zip(("acc", "acc_norm"), correct, bcorrect, strict=True):
            diff = np.asarray(live) - np.asarray(plain)
            result["flips"][metric] = dict(
                gained=int((diff > 0).sum()),
                lost=int((diff < 0).sum()),
                mix_minus_base=float(diff.mean()),
            )
            # Tiny sufficient statistic, no questions, answers or prompt IDs in the archive.
            result["paired_correct"][metric] = dict(
                mix="".join(map(str, live)), base_only="".join(map(str, plain))
            )
    return result


def continuation_scores(m, h, info, y, greedy=False, with_base=False):
    row, col = (y >= 0).nonzero(as_tuple=True)
    target = y[row, col]
    logits = m.head(h[row, col]).float()
    lp = logits.log_softmax(-1)
    base = F.nll_loss(lp, target, reduction="none")
    loss = base
    p = info["pointer"]
    if p is not None:
        alpha = p["alpha"][row, col]
        src = p["src"][row]
        mass = (alpha * (src == target[:, None])).sum(-1)
        gate, active, lam = apply_confidence(p, lp.detach().amax(-1), (row, col))
        loss = mix_nll(base, mass, gate, active)
    correct = None
    if greedy:
        if p is not None:
            vals = logits.softmax(-1).mul_(1.0 - lam[:, None])
            logits = vals.scatter_add_(-1, src.clamp_max(V - 1), lam[:, None] * alpha)
        correct = logits.argmax(-1) == target
    return (loss, correct, base) if with_base else (loss, correct)


@torch.inference_mode()
def score_documents(m, docs, rare, lengths, dev, bs=8, *, keep_traces=True):
    """One forward per segment for every frozen guard. Keep document-level traces."""
    if not docs or any(len(doc) == 0 for doc in docs):
        raise ValueError("empty evaluation domain")
    m.eval()
    context = m.c.context
    lens = torch.as_tensor(lengths, device=dev)
    totals = np.zeros((len(docs), 4), dtype=np.float64)
    order = sorted(range(len(docs)), key=lambda i: -len(docs[i]))
    traces = [[] for _ in docs] if keep_traces else None
    nrare = 0
    for lo in range(0, len(order), bs):
        ids = order[lo : lo + bs]
        masks = {i: repeats(docs[i], rare) for i in ids}
        nrare += sum(int(mask.sum()) for mask in masks.values())
        for off in range(0, len(docs[ids[0]]), context):
            group = [i for i in ids if len(docs[i]) > off]
            width = min(context, len(docs[group[0]]) - off)
            x = np.full((len(group), width), BOS, np.int64)
            y = np.full_like(x, -100)
            rep = np.zeros_like(y, dtype=bool)
            for row, i in enumerate(group):
                doc = docs[i]
                part = doc[off : off + width]
                x[row, 0] = doc[off - 1] if off else BOS
                x[row, 1 : len(part)] = part[:-1]
                y[row, : len(part)] = part
                rep[row, : len(part)] = masks[i][off : off + len(part)]
            x, y, rep = [torch.as_tensor(a, device=dev) for a in (x, y, rep)]
            with amp(dev):
                nll, base, info = m.nll(x, y, isolated=_SINGLE)
            bits = nll.double() / math.log(2)
            size = lens[y.clamp_min(0)] * (y >= 0)
            sums = torch.stack((bits, size, bits * rep, size * rep), dim=2).sum(1)
            totals[group] += sums.cpu().numpy()
            if keep_traces:
                lam = torch.zeros_like(base) if m.vanilla else info["pointer"]["lam"]
                rows = torch.stack((-base, -nll, lam, size.float()), -1).cpu()
                for row, i in enumerate(group):
                    traces[i].append(rows[row, : min(width, len(docs[i]) - off)].clone())
            del info
    bits, nb, rbits, rbytes = totals.sum(0)
    if not (totals[:, 1] > 0).all() or not (totals[:, 3] <= totals[:, 1]).all():
        raise ValueError("invalid evaluation byte counts")
    metrics = dict(
        bpb=aggregate(bits, nb),
        rare_bpb=aggregate(rbits, rbytes),
        bits=float(bits),
        bytes=int(nb),
        rare_bits=float(rbits),
        rare_bytes=int(rbytes),
        tokens=sum(map(len, docs)),
        rare_tokens=nrare,
        n_docs=len(docs),
        by_document=totals.tolist(),
    )
    return metrics, [torch.cat(parts) for parts in traces] if keep_traces else None


def overwrite_docs(tok, n=96, seed=939):
    """Repeated old records followed by a correction and a delayed query."""
    import random

    rng = random.Random(seed)
    result = []
    for i in range(n):
        old, fresh, other = rng.sample(range(10000, 99999), 3)
        key = f"project_{i:03d}"
        s = (
            f"The access code for {key} is {old}.\n" * (2 + i % 4)
            + f"Correction: invalidate {old}. The access code for {key} is {fresh}.\n"
            + f"The unrelated backup code is {other}.\n" * (1 + i % 3)
            + f"Current record: the access code for {key} is {fresh}.\n"
        )
        result.append(np.asarray(tok.encode(s).ids, dtype=np.uint16))
    return result


def natural(m, val, rare, lengths, dev, bs, *, guard=True, overwrite=None):
    guard = guard and not m.vanilla
    domains, heldout, calibration = {}, {}, []
    for domain in (*MIX, "wiki"):
        domains[domain], docs = score_documents(
            m, val[domain], rare, lengths, dev, bs, keep_traces=guard
        )
        if guard:
            cut = max(1, len(docs) // 8) if len(docs) > 1 else 0
            calibration.extend(docs[:cut])
            heldout[domain] = docs[cut:]
    result = dict(
        domains=domains,
        weighted_bpb=weighted(domains, "bpb"),
        rare_bpb=weighted(domains, "rare_bpb"),
    )
    if guard:
        _, heldout["overwrite"] = score_documents(m, overwrite, rare, lengths, dev, bs)
        result["bayes"] = dict(
            applicable=True, mode="copydoc", **bayes.evaluate(heldout, calibration)
        )
    elif m.vanilla:
        result["bayes"] = dict(applicable=False, mode="base_only", domains={})
    return result


def _greedy_tail(m, h, info, n):
    from v11_core import full_probs

    p = (
        None
        if m.vanilla
        else {
            k: (v[:, -n:] if k != "src" and v.ndim >= 2 else v) for k, v in info["pointer"].items()
        }
    )
    return full_probs(m.head(h[:, -n:]), p).argmax(-1)


@torch.inference_mode()
def draft_batch(m, x, y):
    """Measure teacher accuracy and free-running greedy verification separately.

    x is one held-out prefix per row with exactly one initial BOS. Predictions
    used for speculative acceptance never consume held-out continuations.
    """
    from v11_core import masks
    from v11_models import draft_targets

    if not m.k:
        raise ValueError("draft evaluation is unavailable on E4")
    if x.size(1) + 1 > m.c.context or x.shape != y.shape or x.size(1) < 3:
        raise ValueError("invalid prefix shape")
    prepared = masks(x, None, False)
    h, info = m.features(x, prepared=prepared)
    drafts = m.drafts(h, x, prepared)
    counters = []
    for k, draft in enumerate(drafts, 1):
        target = draft_targets(y, prepared[0], k)
        valid = target >= 0
        correct = m.head(draft).argmax(-1) == target
        counters.extend(((correct & valid).sum(), valid.sum()))
    current = _greedy_tail(m, h, info, 1)
    first_ids = torch.cat((x, current), 1)
    # The final placeholder is shifted out by MTP, so no future hidden state is read.
    d1 = m.mtp(F.pad(h, (0, 0, 0, 1)), first_ids, m, isolated=_SINGLE)
    proposal = m.head(d1[:, -1:]).argmax(-1)
    verified, extra = m.features(first_ids, isolated=_SINGLE)
    actual = _greedy_tail(m, verified, extra, 1)
    counters.append((proposal == actual).sum())
    return torch.stack(counters)


def _draft_rates(counts, n, k):
    if n < 1:
        raise ValueError("no eligible held-out prefixes")
    result = dict(prefixes=n, k=k)
    for depth in range(k):
        good, total = counts[2 * depth : 2 * depth + 2]
        result[f"t_plus_{depth + 2}"] = dict(correct=good, targets=total, accuracy=good / total)
    first = counts[2 * k]
    result.update(
        first_accepted=first, first_rate=first / n, mean_tokens_per_verification=1.0 + first / n
    )
    return result


@torch.inference_mode()
def draft_probe(m, val, dev, bs, *, prefix=64, per_domain=128):
    """Fixed prefixes for the joint-draft arms. E4 has no draft computation."""
    if not m.k:
        return dict(applicable=False, k=0)
    m.eval()
    totals = torch.zeros(3 * m.k, device=dev, dtype=torch.long)
    n = 0
    domains = {}
    for key in (*MIX, "wiki"):
        docs = [doc[:prefix] for doc in val[key] if len(doc) >= prefix][:per_domain]
        counts = torch.zeros_like(totals)
        for start in range(0, len(docs), bs):
            y = torch.as_tensor(np.stack(docs[start : start + bs]), device=dev, dtype=torch.long)
            x = F.pad(y[:, :-1], (1, 0), value=BOS)
            with amp(dev):
                counts += draft_batch(m, x, y)
        domains[key] = _draft_rates(counts.tolist(), len(docs), m.k)
        n += len(docs)
        totals += counts
    return dict(
        applicable=True,
        **_draft_rates(totals.tolist(), n, m.k),
        domains=domains,
        prefix_length=prefix,
        estimator="fixed-prefix greedy main-model verification",
    )


class ValidationProbe:
    """Fixed, fingerprinted held-out prefixes for both learning-curve axes.

    Use equal document indices across models and seeds. Each row has only one
    document, right padding cannot affect its scored prefix. The final score
    still uses every document via natural().
    """

    def __init__(self, val, byte_lengths, dev, *, prefix=512, per_domain=8):
        import hashlib

        h = hashlib.sha256()
        self.windows, self.dev, counts = {}, dev, {}
        for domain in (*MIX, "wiki"):
            source = val[domain]
            n = min(len(source), per_domain)
            if n < 1:
                raise ValueError("empty probe domain")
            documents = [source[i * len(source) // n][:prefix] for i in range(n)]
            width = max(map(len, documents))
            x = np.full((n, width), BOS, dtype=np.int64)
            y = np.full_like(x, -100)
            for i, ids in enumerate(documents):
                if not len(ids):
                    raise ValueError("empty probe document")
                y[i, : len(ids)] = ids
                x[i, 1 : len(ids)] = ids[:-1]
            size = int(np.asarray(byte_lengths, dtype=np.int64)[y[y >= 0]].sum())
            if not size:
                raise ValueError("no bytes in validation probe")
            h.update(f"{domain}:{n}:{width}:{size}".encode())
            h.update(y.astype("<i4").tobytes())
            counts[domain] = dict(documents=n, bytes=size, tokens=int((y >= 0).sum()))
            self.windows[domain] = (
                torch.as_tensor(x, device=dev),
                torch.as_tensor(y, device=dev),
                size,
            )
        self.identity = dict(
            sha256=h.hexdigest(), domains=counts, prefix=prefix, per_domain=per_domain
        )

    @torch.inference_mode()
    def __call__(self, model, route_observer=None):
        previous = model.training
        model.eval()
        try:
            scores = {}
            with amp(self.dev):
                for key, (x, y, size) in self.windows.items():
                    nll, _, info = model.nll(x, y, isolated=_SINGLE)
                    if route_observer is not None:
                        route_observer(key, info["moe"], y >= 0)
                    scores[key] = float(nll.double().sum() / (math.log(2) * size))
            if not all(math.isfinite(z) and z >= 0.0 for z in scores.values()):
                raise FloatingPointError("invalid validation probe")
            return dict(mix_bpb=sum(scores[k] * w / 100 for k, w in MIX.items()), domains=scores)
        finally:
            model.train(previous)
