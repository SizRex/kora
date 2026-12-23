"""Frozen-model, document-local calibration of a normalized CopyDoc mixture.

All logs are natural except quantities explicitly reported in bits/BPB.
log_base and log_kora always refer to the SAME observed target and hidden state.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

LN2 = math.log(2.0)
CUTS = (0.05, 0.15, 0.35)  # fixed in advance, based on the original confidence gate


def classes(g):
    return sum((g >= cutoff).long() for cutoff in CUTS)


def factor(d, which):
    """Posterior weight on the original gate. d has one trailing dimension of 4."""
    rho = torch.sigmoid((F.logsigmoid(d) + LN2).sum(-1))
    w = torch.sigmoid(d.gather(-1, which[..., None]).squeeze(-1))
    return rho + (1.0 - rho) * w


def interpolate(log_base, log_kora, weight):
    """Log likelihood of a probability-space interpolation, including the endpoints."""
    return torch.logaddexp(log_base + torch.log1p(-weight), log_kora + weight.log())


class BayesianCopyGuard(torch.nn.Module):
    """Call predict before observing the token. Never feed an adapted score to observe."""

    def __init__(self, *, device="cpu", dtype=torch.float32):
        super().__init__()
        self.register_buffer("d", torch.zeros(4, dtype=dtype, device=device))

    @torch.no_grad()
    def reset(self):
        self.d.zero_()

    def predict(self, g):
        if g.ndim != 0:
            raise ValueError("the streaming guard operates on one document and position")
        return g * factor(self.d, classes(g))

    @torch.no_grad()
    def observe(self, g, log_base, log_kora):
        self.d.scatter_add_(0, classes(g).reshape(1), (log_kora - log_base).reshape(1).to(self.d))


def exclusive(values, bos=None):
    """[T,4] exclusive scan. Packed BOS never subtracts a rounded earlier prefix."""
    if bos is None:
        return F.pad(values[:-1].cumsum(0), (0, 0, 1, 0))
    if bos.shape != values.shape[:1] or bos.dtype != torch.bool:
        raise ValueError("expected one Boolean BOS marker per token")
    doc = bos.long().cumsum(0)
    out = values
    stride = 1
    while stride < values.size(0):
        valid = doc[stride:] == doc[:-stride]
        updated = out[stride:] + torch.where(valid[:, None], out[:-stride], 0.0)
        out = torch.cat((out[:stride], updated), 0)
        stride *= 2
    return F.pad(out[:-1], (0, 0, 1, 0)).masked_fill(bos[:, None], 0.0)


def trace(log_base, log_kora, g, *, bos=None, multiplier=1.0):
    """Teacher-forced predictions. The current label is excluded from all posterior weights."""
    if not (log_base.ndim == 1 and log_base.shape == g.shape == log_kora.shape and g.numel()):
        raise ValueError("expected a nonempty trace")
    which = classes(g)
    evidence = F.one_hot(which, num_classes=4) * (log_kora - log_base)[:, None]
    d = exclusive(evidence, bos)
    b2_weight = d.sum(-1).sigmoid()
    b3_weight = factor(d, which)
    return dict(
        B0=log_kora,
        B1=interpolate(log_base, log_kora, g.new_tensor(multiplier)),
        B2=interpolate(log_base, log_kora, b2_weight),
        B3=interpolate(log_base, log_kora, b3_weight),
        adjusted=g * b3_weight,
        evidence=evidence,
        prior=d,
    )


def fit_static(calibration):
    """MLE for one fixed multiplier in [0,1] on a disjoint calibration set."""
    if not calibration:
        raise ValueError("empty calibration split")
    delta = torch.cat([doc[:, 1].double() - doc[:, 0].double() for doc in calibration])
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite calibration")
    if (delta >= 0).all():
        return 1.0
    if (delta <= 0).all():
        return 0.0
    # The log likelihood is concave. Scale the derivative by f*(1-f) > 0.
    lo, hi = 0.0, 1.0
    for _ in range(48):
        f = (lo + hi) / 2.0
        if (torch.sigmoid(delta + math.log(f / (1.0 - f))) - f).sum() > 0:
            lo = f
        else:
            hi = f
    return (lo + hi) / 2.0


def document(doc, multiplier):
    """One row per token: log b(y), log p1(y), g, UTF-8 bytes."""
    log_base, log_kora, g, size = doc.double().unbind(-1)
    if (
        not torch.isfinite(doc).all()
        or (size < 1).any()
        or (g < 0).any()
        or (g > 1).any()
        or (log_base > 1e-6).any()
        or (log_kora > 1e-6).any()
    ):
        raise ValueError("invalid frozen distributions")
    t = trace(log_base, log_kora, g, multiplier=multiplier)
    bits = {name: float(-t[name].sum() / LN2) for name in ("B0", "B1", "B2", "B3")}
    d = t["evidence"].sum(0) / LN2
    gain = float((-d).clamp_min(0.0).sum())
    best = bits["B0"] - gain
    if bits["B3"] > min(bits["B0"] + 1.0, best + 5.0) + 1e-8:
        raise ArithmeticError("document regret bound violated")
    return dict(
        **bits,
        G_oracle=gain,
        min_16=best,
        bytes=int(size.sum()),
        tokens=len(doc),
        class_gain_bits=d.tolist(),
        class_counts=classes(g).bincount(minlength=4).tolist(),
    )


def evaluate(groups, calibration):
    """Report document-level guarantees and pooled BPB on frozen, unmodified traces."""
    multiplier = fit_static(calibration)
    report = {}
    for domain, docs in groups.items():
        rows = [document(doc, multiplier) for doc in docs]
        if not rows:
            raise ValueError("empty test split")
        nb = sum(row["bytes"] for row in rows)
        report[domain] = dict(
            bpb={key: sum(row[key] for row in rows) / nb for key in ("B0", "B1", "B2", "B3")},
            G_oracle_bits=sum(row["G_oracle"] for row in rows),
            G_oracle_bpb=sum(row["G_oracle"] for row in rows) / nb,
            max_vs_Kora_bits=max(row["B3"] - row["B0"] for row in rows),
            max_vs_min16_bits=max(row["B3"] - row["min_16"] for row in rows),
            bytes=nb,
            documents=len(rows),
            by_document=rows,
        )
    return dict(
        B1_multiplier=multiplier,
        calibration_docs=len(calibration),
        class_edges=list(CUTS),
        protected_prior=0.5,
        domains=report,
    )
