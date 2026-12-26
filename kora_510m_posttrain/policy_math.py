"""Differentiable DualCopyDoc laws for KL, acceptance and sampled-policy scoring."""

from __future__ import annotations

import math
from contextlib import contextmanager

from posttrain_common import BOS, END, EOS, SPECIAL
import torch
import torch.nn.functional as F


@contextmanager
def route_trace(model):
    """Observe the production first-max, then first-max-without-first routing rule."""
    captures, handles = [], []

    @torch.no_grad()
    def capture(experts, output):
        ranked = output.detach().float() + experts.bias
        first = ranked.argmax(-1, keepdim=True)
        second = ranked.scatter(1, first, -torch.inf).argmax(-1, keepdim=True)
        captures.append(torch.cat((first, second), 1).to(torch.int16))

    for i in model.c.sites:
        e = model.layers[i].experts
        handles.append(e.router.register_forward_hook(lambda m, args, out, e=e: capture(e, out)))
    try:
        yield captures
    finally:
        for hook in handles:
            hook.remove()


def trace_tensor(trace, ids):
    return torch.stack(trace, 1).reshape(*ids.shape, len(trace), 2)


def pointer_projections(ptr, h):
    with torch.autocast(h.device.type, enabled=False):
        h = h.float()
        q = ptr._rms_head(ptr.q(h).float().unflatten(-1, (2, 32)), ptr.qn_w)
        k = ptr._rms_head(ptr.k(h).float().unflatten(-1, (2, 32)), ptr.kn_w)
        v = ptr.v(h).float().unflatten(-1, (2, 32))
        return q, k, v, ptr.head_ctrl(h).float()


class PointerRows:
    """Full normalized target law. Score only the requested query positions.

    Each Witness reads a shifted *raw* preceding row. The key on source column s
    comes from s-1, the value and token from s. Repeated source IDs add mass.
    """

    def __init__(self, model, ids, h, info, projections=None):
        self.model, self.ids, self.h, self.info = model, ids, h.float(), info
        self.q, self.k, self.v, self.ctrl = (
            pointer_projections(model.pointer, self.h) if projections is None else projections)

    def logp(self, cols):
        model, x, h, info = self.model, self.ids, self.h, self.info
        with torch.autocast(x.device.type, enabled=False):
            ptr, vocab = model.pointer, model.c.vocab
            prev, prev2, docs = info["prev"], info["prev2"], info["docs"]
            n = len(cols)
            both = torch.cat(((cols - 1).clamp_min(0), cols))
            query, ctrl = self.q[:, both], self.ctrl[:, both]
            key = F.pad(self.k[:, :-1], (0, 0, 0, 0, 1, 0))
            dist = both[:, None] - torch.arange(x.size(1), device=x.device)
            legal = ((dist >= 0)[None] & (docs[:, both, None] == docs[:, None, :])
                     & (x[:, both, None] != BOS) & (x[:, None, :] != BOS)
                     & (prev[:, None, :] != vocab))
            same = (x[:, both, None] == prev[:, None, :]) & (prev[:, None, :] != BOS)
            two = same & (prev[:, both, None] == prev2[:, None, :]) & (prev2[:, None, :] != vocab)
            live = legal[:, n:]
            enabled = live.any(-1)
            confirmed = same[:, n:] & (prev2[:, None, :] != vocab) & live
            hist_size = (live.sum(-1, keepdim=True) - 1).clamp_min(0)
            peaks, sharps, lifts, contexts, alphas = [], [], [], [], []
            for j in range(2):
                scale = ptr.log_scale[j].clamp(math.log(.125), math.log(4.)).exp() / math.sqrt(32)
                scores = torch.bmm(query[:, :, j], key[:, :, j].mT) * scale
                self_logit = ctrl[..., 3] if j == 0 else ptr.self_bias_1.expand_as(ctrl[..., 3])
                scores = scores + (ptr.beta1[j] * same + ptr.beta2[j] * two)
                scores = scores + (2 * ctrl[..., j + 1].tanh()[..., None] * dist.clamp_min(0).float().log1p()
                                   + 2 * self_logit.tanh()[..., None] * (dist == 0))
                floor = torch.finfo(scores.dtype).min
                raw = scores[:, :n].masked_fill(~legal[:, :n], floor).softmax(-1) * legal[:, :n]
                shifted = F.pad(raw[..., :-1], (1, 0)) * (cols > 0)[None, :, None]
                ratio = shifted * hist_size
                local = (ratio.log1p() - math.log(2)).clamp_max(3.) * confirmed
                lift = ((ratio * confirmed).sum(-1).log1p() - confirmed.sum(-1).float().log1p()).clamp(-3, 3)
                final = (scores[:, n:] + ptr.witness[j].credit * local).masked_fill(~live, floor)
                alpha = final.softmax(-1) * live
                alphas.append(alpha)
                contexts.append(torch.bmm(alpha, self.v[:, :, j]))
                peaks.append(final.amax(-1).masked_fill(~enabled, 0.))
                sharps.append(alpha.amax(-1).clamp_min(1e-6).log().masked_fill(~enabled, 0.))
                lifts.append(lift)
            pi = (ctrl[:, n:, 0] + sum(ptr.u_cmp[i] * (p[0] - p[1])
                                      for i, p in enumerate((peaks, sharps, lifts)))).sigmoid()
            peak = pi * peaks[0] + (1 - pi) * peaks[1]
            hidden = h[:, cols]
            gate = ptr.gate(torch.cat([hidden, *contexts, peak[..., None]], -1)).float().squeeze(-1)
            gate = gate + (pi * ptr.witness[0].trust * lifts[0] + (1 - pi) * ptr.witness[1].trust * lifts[1]
                           + ptr.w_sharp[0] * sharps[0] + ptr.w_sharp[1] * sharps[1])
            base = F.linear(hidden, model.emb.weight.float()).float().log_softmax(-1)
            guard = (base.detach().amax(-1).clamp(-12., 0.) + 3.) / 3
            gate = gate + ptr.confidence * guard
            alpha = pi[..., None] * alphas[0] + (1 - pi[..., None]) * alphas[1]
            copy = torch.zeros_like(base).scatter_add(-1, x[:, None, :].expand_as(alpha), alpha)
            log_copy = copy.masked_fill(copy == 0, 1.).log().masked_fill(copy == 0, -torch.inf)
            mix = torch.logaddexp(base + F.logsigmoid(-gate)[..., None],
                                 log_copy + F.logsigmoid(gate)[..., None])
            return torch.where(enabled[..., None], mix, base)


def target_rows(model, ids):
    if model.training:
        raise ValueError("Policy scoring requires deterministic eval mode")
    h, info = model.features(ids)
    return PointerRows(model, ids, h, info)


def policy_law(logp, temperature=1., allowed=None):
    """Return log probabilities under exactly the policy that can draw a response."""
    if not 0 < temperature <= 10:
        raise ValueError("Temperature must be positive")
    scaled = logp.float() / temperature
    if allowed is None:
        scaled = scaled.clone()
        scaled[..., [BOS, SPECIAL.index("<|system|>"), SPECIAL.index("<|user|>"),
                     SPECIAL.index("<|assistant|>")]] = -torch.inf
    else:
        mask = torch.zeros(logp.size(-1), dtype=torch.bool, device=logp.device)
        if not allowed or min(allowed) <= 0 or max(allowed) >= logp.size(-1):
            raise ValueError("Invalid constrained response support")
        mask[list(allowed)] = True
        scaled = scaled.masked_fill(~mask, -torch.inf)
    return scaled.log_softmax(-1)


def entropy(logp):
    logp = logp.float()
    return -(logp.exp() * logp.masked_fill(torch.isneginf(logp), 0.)).sum(-1)


def kl_div(logp, reference):
    logp, reference = logp.float(), reference.float()
    support = torch.isfinite(logp)
    delta = logp.masked_fill(~support, 0.) - reference.masked_fill(~support, 0.)
    return (logp.exp() * delta).sum(-1)


def acceptance(logp, logq):
    """Greedy agreement and exact independent rejection acceptance per anchor."""
    if logp.shape != logq.shape:
        raise ValueError("Policy and draft shapes differ")
    return ((logp.argmax(-1) == logq.argmax(-1)).double(),
            torch.minimum(logp.double().exp(), logq.double().exp()).sum(-1).clamp_max(1.))


def terminal(ids):
    return (ids == END) | (ids == EOS)
