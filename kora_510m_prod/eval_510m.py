"""Held-out byte-normalized evaluation and optional local downstream probes."""

from __future__ import annotations

import importlib.util
import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from checkpoint_510m import capture_rng, restore_rng
from config_510m import BOS, IGNORE, SPECIAL
from data_pack_510m import MASK, TOKEN, Shards

DOMAINS = ("en", "cosmo", "code", "wiki")
PROBES = ("arc", "lambada", "mbpp")


def tokenizer_bytes(path, vocab):
    """Kora's ByteLevel BPE maps each original byte to one Unicode code point."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    model = payload["model"]
    mapping = model["vocab"]
    if (model.get("type") != "BPE" or payload.get("decoder", {}).get("type") != "ByteLevel"
            or sorted(mapping.values()) != list(range(vocab))
            or [mapping.get(s) for s in SPECIAL] != list(range(len(SPECIAL)))):
        raise ValueError("Require Kora ByteLevel BPE with the configured vocabulary and special IDs")
    table = torch.zeros(vocab, dtype=torch.int64)
    for symbol, idx in mapping.items():
        if idx >= len(SPECIAL):
            table[idx] = len(symbol)
    return table


@contextmanager
def evaluation(model):
    """Diagnostics and optional probes must not consume training RNG draws."""
    mode = model.training
    device = model.emb.weight.device
    rng = capture_rng(device)
    model.eval()
    if getattr(model, "_bf16_shadow", None):
        model.refresh_bf16_shadow()
    try:
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            yield
    finally:
        model.train(mode)
        restore_rng(rng, device)


def heldout_windows(source, context, limit):
    """The final evaluation row alone may be padded. Its extra positions are never scored."""
    x = np.zeros(context, dtype=np.int64)
    y = np.full(context, IGNORE, dtype=np.int64)
    col = windows = 0
    for doc in source.documents():
        pos = 0
        while pos < len(doc)-1:
            count = min(context-col, len(doc)-1-pos)
            x[col:col+count] = doc[pos:pos+count] & TOKEN
            labels = doc[pos+1:pos+count+1]
            y[col:col+count] = np.where(labels < MASK, labels.astype(np.int64), IGNORE)
            pos += count
            col += count
            if col == context:
                yield torch.from_numpy(x), torch.from_numpy(y)
                windows += 1
                if windows == limit:
                    return
                x = np.zeros(context, dtype=np.int64)
                y = np.full(context, IGNORE, dtype=np.int64)
                col = 0
    if col:
        yield torch.from_numpy(x), torch.from_numpy(y)


class Heldout:
    def __init__(self, path, byte_lengths, *, context, windows=8):
        if windows < 1:
            raise ValueError("At least one evaluation window is required per domain")
        self.table = byte_lengths.cpu()
        self.samples = {}
        for domain in DOMAINS:
            shard = Shards(Path(path)/f"{domain}.bin", len(byte_lengths))
            try:
                self.samples[domain] = list(heldout_windows(shard, context, windows))
            finally:
                shard.close()

    def __call__(self, model):
        dev = model.emb.weight.device
        metrics = {}
        with evaluation(model):
            for domain, windows in self.samples.items():
                total = torch.zeros((), device=dev, dtype=torch.float64)
                nbytes = 0
                for x, y in windows:
                    widths = self.table[y.clamp_min(0)]
                    keep = (y >= len(SPECIAL)) & (widths > 0)
                    if model.mtp_only:
                        keep &= x.ne(BOS)
                        keep[0] = False
                    nbytes += int(widths[keep].sum())
                    _, info = model(x[None].to(dev), y[None].to(dev))
                    nll = info["draft_nll"] if model.mtp_only else info["mix"]
                    total.add_(nll[0].double().masked_fill(~keep.to(dev), 0.).sum())
                if not nbytes or not bool(torch.isfinite(total)):
                    raise ValueError(f"No finite, byte-bearing held-out targets in {domain}")
                metrics[domain] = dict(bytes=nbytes, bpb=float(total)/(math.log(2)*nbytes))
        nbytes = sum(rec["bytes"] for rec in metrics.values())
        return dict(domains=metrics, objective="draft" if model.mtp_only else "target",
                    mix_bpb=sum(rec["bytes"]*rec["bpb"]
                    for rec in metrics.values())/nbytes)


@torch.no_grad()
def next_probabilities(model, x):
    """Exact final-row mixture for short greedy probes. Only two score rows are needed."""
    if model.training:
        raise ValueError("Probe in eval mode")
    h, info = model.features(x)
    ptr = model.pointer
    a, b, docs = info["prev2"], info["prev"], info["docs"]
    t = x.size(1)
    n = min(t, 2)
    q = ptr._rms_head(ptr.q(h[:, -n:]).float().unflatten(-1, (2, 32)), ptr.qn_w)
    k = ptr._rms_head(ptr.k(h).float().unflatten(-1, (2, 32)), ptr.kn_w)
    k = F.pad(k[:, :-1], (0, 0, 0, 0, 1, 0))
    v = ptr.v(h).float().unflatten(-1, (2, 32))
    ctrl = ptr.head_ctrl(h[:, -n:]).float()
    pos = torch.arange(t, device=x.device)
    dist = pos[-n:, None] - pos[None, :]
    legal = ((dist >= 0)[None] & (docs[:, -n:, None] == docs[:, None, :])
             & (x[:, -n:, None] != BOS) & (x[:, None, :] != BOS)
             & (b[:, None, :] != model.c.vocab))
    same = (x[:, -n:, None] == b[:, None, :]) & (b[:, None, :] != BOS)
    two = same & (b[:, -n:, None] == a[:, None, :]) & (a[:, None, :] != model.c.vocab)
    confirmed = same[:, -1] & (a != model.c.vocab) & legal[:, -1]
    enabled = legal[:, -1].any(-1)
    peaks, sharps, lifts, contexts, attention = [], [], [], [], []
    with torch.autocast(h.device.type, enabled=False):
        for j in range(2):
            scale = ptr.log_scale[j].clamp(math.log(0.125), math.log(4.)).exp()/math.sqrt(32)
            scores = torch.bmm(q[:, :, j], k[:, :, j].mT)*scale
            self_logit = ctrl[..., 3] if j == 0 else ptr.self_bias_1.expand_as(ctrl[..., 3])
            scores += ptr.beta1[j]*same + ptr.beta2[j]*two
            scores += (2*ctrl[..., j+1].tanh()[..., None]*dist.clamp_min(0).float().log1p()
                       + 2*self_logit.tanh()[..., None]*(dist == 0))
            raw = scores.masked_fill(~legal, torch.finfo(torch.float32).min).softmax(-1)*legal
            previous = F.pad(raw[:, 0, :-1], (1, 0)) if n == 2 else torch.zeros_like(raw[:, 0])
            ratio = previous*(legal[:, -1].sum(-1, keepdim=True)-1).clamp_min(0)
            local = (ratio.log1p()-math.log(2)).clamp_max(3.)*confirmed
            lift = ((ratio*confirmed).sum(-1).log1p()-confirmed.sum(-1).float().log1p()).clamp(-3, 3)
            final = (scores[:, -1]+ptr.witness[j].credit*local).masked_fill(
                ~legal[:, -1], torch.finfo(torch.float32).min)
            alpha = final.softmax(-1)*legal[:, -1]
            attention.append(alpha)
            contexts.append(torch.bmm(alpha[:, None], v[:, :, j])[:, 0])
            peaks.append(final.amax(-1).masked_fill(~enabled, 0.))
            sharps.append(alpha.amax(-1).clamp_min(1e-6).log().masked_fill(~enabled, 0.))
            lifts.append(lift)
        pi = (ctrl[:, -1, 0] + sum(ptr.u_cmp[i]*(p[0]-p[1])
              for i, p in enumerate((peaks, sharps, lifts)))).sigmoid()
        peak = pi*peaks[0] + (1-pi)*peaks[1]
    gate = ptr.gate(torch.cat([h[:, -1], *contexts, peak[:, None]], -1)).float().squeeze(-1)
    gate += (pi*ptr.witness[0].trust*lifts[0] + (1-pi)*ptr.witness[1].trust*lifts[1]
             + ptr.w_sharp[0]*sharps[0] + ptr.w_sharp[1]*sharps[1])
    logp = F.linear(h[:, -1], model.emb.weight).float().log_softmax(-1)
    guard = (logp.amax(-1).clamp(-12., 0.)+3.)/3
    lam = (gate+ptr.confidence*guard).sigmoid().masked_fill(~enabled, 0.)[:, None]
    alpha = pi[:, None]*attention[0] + (1-pi[:, None])*attention[1]
    return (logp.exp()*(1-lam)).scatter_add_(1, x, lam*alpha)


def _continuation(model, prefix, tokens, *, greedy=False):
    if (not prefix or prefix[0] != BOS or not tokens or len(prefix)+len(tokens)-1 > model.c.context
            or any(not 0 < i < model.c.vocab for i in prefix[1:]+tokens)):
        raise ValueError("Probe needs one BOS-prefixed document and a nonempty in-context completion")
    dev = model.emb.weight.device
    ids = torch.tensor([prefix+tokens], dtype=torch.long, device=dev)
    if greedy:
        for i, target in enumerate(tokens):
            prob = next_probabilities(model, ids[:, :len(prefix)+i])
            if int(prob.argmax(-1)[0]) != target:
                return False
        return True
    _, info = model(ids[:, :-1], ids[:, 1:])
    return float(info["mix"][:, -len(tokens):].double().sum())


def probes(model, directory=None, *, hook=None, step=0, limit=32):
    """An explicit local hook can supply the project's full benchmark harness."""
    results = {}
    with evaluation(model):
        if directory is not None:
            for task in PROBES:
                path = Path(directory)/f"{task}.jsonl"
                if not path.is_file():
                    continue
                total = count = examples = 0
                with path.open(encoding="utf-8") as f:
                    for line in f:
                        if examples >= limit:
                            break
                        rec = json.loads(line)
                        prefix = rec["prefix"]
                        if task == "arc":
                            scores = [_continuation(model, prefix, option)/len(option)
                                      for option in rec["choices"]]
                            total += min(range(len(scores)), key=scores.__getitem__) == rec["answer"]
                            count += 1
                        elif task == "lambada":
                            total += _continuation(model, prefix, rec["target"], greedy=True)
                            count += 1
                        else:
                            total += _continuation(model, prefix, rec["target"])
                            count += len(rec["target"])
                        examples += 1
                if count:
                    metric = dict(arc="accuracy_length_normalized", lambada="exact_match",
                                  mbpp="reference_nll_per_token")[task]
                    results[task] = {metric: total/count, "examples": examples}
        if hook is not None:
            spec = importlib.util.spec_from_file_location("kora_local_probe", hook)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            results["external"] = module.run(model=model, step=step, tasks=PROBES)
    return results

