"""Read-only router telemetry. Churn compares the same held-out tokens at successive probes."""

from __future__ import annotations

import math

import numpy as np
import torch

from v11_contract import EXPERTS, TOP_K


def distribution(counts):
    c = np.asarray(counts, dtype=np.float64)
    n = float(c.sum())
    if not n:
        return dict(max_mean=0.0, cv=0.0, effective_experts=0.0, dead_experts=len(c))
    p = c[c > 0] / n
    return dict(
        max_mean=float(c.max() / c.mean()),
        cv=float(c.std() / c.mean()),
        effective_experts=math.exp(float(-np.dot(p, np.log(p)))),
        dead_experts=int((c == 0).sum()),
    )


class Health:
    """One instance per arm. Nothing in this object participates in the forward pass."""

    def __init__(self, model, warmup):
        self.sites = tuple(map(str, model.sites))
        self.warmup = warmup
        self.totals = np.zeros((len(self.sites), EXPERTS + 7), dtype=np.float64)
        self.after_warmup = np.zeros((len(self.sites), EXPERTS), dtype=np.float64)
        self.alpha = np.zeros((len(self.sites), 4))
        self.streak = np.zeros(len(self.sites), dtype=np.int64)
        self.max_streak = self.streak.copy()
        self.valid = self.steps = self.proposals = self.retries = 0
        self.discarded = 0
        self.previous = {}
        self.churn = []
        self.probes = []
        self.peak = 0.0

    @torch.no_grad()
    def probe(self, domain, details, valid):
        if not self.sites:
            return
        if tuple(details) != self.sites:
            raise RuntimeError("missing probe routes")
        ids = torch.stack([row["ids"][valid] for row in details.values()]).cpu()
        if bool((ids[..., 0] == ids[..., 1]).any()):
            raise RuntimeError("duplicate expert on validation")
        prev = self.previous.get(domain)
        fraction = None
        if prev is not None:
            # Top-2 order changes alone do not count as a replacement.
            kept = (ids.unsqueeze(-1) == prev.unsqueeze(-2)).any(-1)
            fraction = float((~kept).double().mean())
            self.churn.append((fraction, ids.numel()))
        self.previous[domain] = ids
        counts = torch.stack([torch.bincount(layer.flatten(), minlength=EXPERTS) for layer in ids])
        self.probes.append(
            dict(
                step=self.steps,
                domain=domain,
                tokens=ids.size(1),
                turnover=fraction,
                counts=counts.tolist(),
            )
        )

    def record(self, rows, valid, positions, retries, discarded):
        if not self.sites:
            return
        data = rows.detach().cpu().double().numpy()
        if (
            data.shape != self.totals.shape
            or not np.isfinite(data).all()
            or (data[:, :EXPERTS].sum(1) != valid * TOP_K).any()
            or (data[:, EXPERTS] != 0).any()
            or (data < 0).any()
        ):
            raise RuntimeError("invalid accepted routing statistics or missing assignments")
        self.steps += 1
        self.valid += valid
        self.retries += retries
        self.discarded += discarded
        self.proposals += len(self.sites) * positions * TOP_K
        self.totals += data
        c = data[:, :EXPERTS]
        p = c / (valid * TOP_K)
        ratio = p.max(axis=1) * EXPERTS
        effective = np.exp(-(p * np.log(p.clip(1e-30))).sum(1))
        self.peak = max(self.peak, float(ratio.max()))
        self.alpha += np.column_stack((ratio, p.std(axis=1) * EXPERTS, effective, (c == 0).sum(1)))
        if self.steps > self.warmup:
            self.after_warmup += c
            self.streak = np.where(ratio > 2.0, self.streak + 1, 0)
            self.max_streak = np.maximum(self.max_streak, self.streak)

    def report(self, model):
        if not self.sites:
            return dict(applicable=False, layers={}, dropped=0, retries=0)
        if self.valid < 1:
            raise ValueError("no valid targets")
        layers = {}
        for j, site in enumerate(self.sites):
            row = self.totals[j]
            c = row[:EXPERTS].astype(np.int64)
            if int(c.sum()) != self.valid * TOP_K:
                raise RuntimeError("lost valid expert assignments")
            module = model.layers[int(site)].experts
            layers[site] = dict(
                counts=c.tolist(),
                **distribution(c),
                mean_step_max_mean=float(self.alpha[j, 0] / self.steps),
                mean_step_cv=float(self.alpha[j, 1] / self.steps),
                mean_step_effective=float(self.alpha[j, 2] / self.steps),
                mean_step_dead=float(self.alpha[j, 3] / self.steps),
                dead_after_warmup=int((self.after_warmup[j] == 0).sum()),
                consecutive_over_two=int(self.max_streak[j]),
                shared_rms=math.sqrt(float(row[EXPERTS + 3] / self.valid)),
                routed_rms=math.sqrt(float(row[EXPERTS + 4] / self.valid)),
                margin=float(row[EXPERTS + 5] / self.valid),
                top_probability=float(row[EXPERTS + 6] / self.valid),
                bias=module.bias.detach().tolist(),
                ema=module.ema.detach().tolist(),
            )
        n = len(layers)
        means = {
            k: sum(d[k] for d in layers.values()) / n
            for k in (
                "max_mean",
                "cv",
                "effective_experts",
                "shared_rms",
                "routed_rms",
                "margin",
                "top_probability",
                "mean_step_max_mean",
                "mean_step_cv",
                "mean_step_effective",
            )
        }
        work = int(self.totals[:, EXPERTS + 1].sum())
        if work < self.proposals:
            raise RuntimeError("dispatch work smaller than required routing coverage")
        dead = sum(d["dead_after_warmup"] for d in layers.values())
        churn = (
            sum(x * w for x, w in self.churn) / sum(w for _, w in self.churn)
            if self.churn
            else None
        )
        return dict(
            applicable=True,
            layers=layers,
            **means,
            dead_experts=sum(d["dead_experts"] for d in layers.values()),
            dead_after_warmup=dead,
            peak_step_max_mean=self.peak,
            warmup_steps=self.warmup,
            router_churn=churn,
            domain_probes=self.probes,
            valid_assignments=self.valid * n * TOP_K,
            assignments=self.proposals,
            executed_rows=work,
            padding_fraction=work / self.proposals - 1.0,
            retries=self.retries,
            discarded_candidate_rows=self.discarded,
            dropped=0,
            review_required=bool(dead or self.max_streak.max() >= 20),
        )
