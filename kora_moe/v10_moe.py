"""Fine-grained token-local experts. Only a successful optimizer step can change load state."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from v10_contract import EXPERTS, TOP_K
from v10_dispatch import dispatch, histogram


def selection(x, router, bias, *, reference=False):
    """FP32 top two with exact index ties. Bias never enters the differentiable softmax."""
    with torch.autocast(x.device.type, enabled=False):
        if reference:
            # One fixed row tile keeps the FP32 router independent of decode width.
            rows = F.pad(x.float(), (0, 0, 0, (-len(x)) % 16)).view(-1, 16, x.size(-1))
            logits = torch.bmm(rows, router.float().T.expand(len(rows), -1, -1)).reshape(
                -1, len(bias)
            )[: len(x)]
        else:
            logits = F.linear(x.float(), router.float())
        adjusted = logits.detach() + bias
        # argmax takes the first maximum. Mask the winner to get a distinct runner-up.
        first = adjusted.argmax(-1, keepdim=True)
        remaining = adjusted.scatter(-1, first, -torch.inf)
        second = remaining.argmax(-1, keepdim=True)
        ids = torch.cat((first, second), -1)
        p = logits.gather(-1, ids).softmax(-1)
        third = remaining.scatter(-1, second, -torch.inf).amax(-1)
        margin = adjusted.gather(-1, second).squeeze(-1) - third
        return ids, p, margin


class RoutedExperts(nn.Module):
    def __init__(self, d, width, std, experts=EXPERTS):
        super().__init__()
        self.up = nn.Parameter(torch.empty(experts, width, d))
        self.down = nn.Parameter(torch.empty(experts, d, width))
        nn.init.uniform_(self.up, -1.0 / math.sqrt(d), 1.0 / math.sqrt(d))
        nn.init.normal_(self.down, std=std)
        self.router = nn.Linear(d, experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.001)
        self.register_buffer("bias", torch.zeros(experts))
        self.register_buffer("ema", torch.zeros(experts))
        self.path = "exact"
        self.capacity = None

    def forward(self, z, shared, *, trial=False):
        shape, d = z.shape[:-1], z.size(-1)
        x = z.reshape(-1, d)
        reference = (
            not self.training
            and not torch.is_grad_enabled()
            and not z.is_cuda
            and x.dtype == torch.float32
        )
        ids, prob, margin = selection(x, self.router.weight, self.bias, reference=reference)
        path, cap = self.path, self.capacity
        # Evaluation and cache reads never publish a candidate transaction.
        if path == "tiled" and not self.training and not z.is_cuda:
            path = "exact"
        if path == "grouped" and not (z.is_cuda and torch.is_autocast_enabled("cuda")):
            path = "exact"
        if path == "padded" and not self.training and cap is not None:
            cap = None if not z.is_cuda else min(len(x), max(1, math.ceil(len(x) / 4)))
        values, counts, overflow, work = dispatch(
            x, ids, self.up, self.down, path, capacity=cap, trial=trial, reference=reference
        )
        routed = (TOP_K * (prob.unsqueeze(-1) * values.float()).sum(1)).reshape(*shape, d)
        # Keep statistics detached. Squared norms are reduced over features only.
        shared = shared.float()
        result = shared + routed
        with torch.no_grad():
            details = dict(
                ids=ids.view(*shape, TOP_K),
                probs=prob.detach().view(*shape, TOP_K),
                margin=margin.view(*shape),
                counts=counts,
                overflow=overflow,
                work=work,
                shared_ms=shared.detach().square().mean(-1),
                routed_ms=routed.detach().square().mean(-1),
            )
        return result, details

    @torch.no_grad()
    def commit(self, counts):
        """Counts may sum any number of microbatches. Empty and eval commits are no-ops."""
        if not self.training:
            return
        c = counts.float()
        denominator = c.sum()
        r = (len(self.bias) * c / denominator.clamp_min(1.0) - 1.0).clamp(-1.0, 4.0)
        ema = 0.85 * self.ema + 0.15 * r
        update = self.bias - 0.025 * torch.tanh(2.0 * ema)
        b = (update - update.mean()).clamp(-6.0, 6.0)
        self.ema.copy_(torch.where(denominator > 0, ema, self.ema))
        self.bias.copy_(torch.where(denominator > 0, b, self.bias))

    @torch.no_grad()
    def after_step(self, ids, valid):
        self.commit(histogram(ids, len(self.bias), valid))


def routing_stats(details, valid):
    """Return one small fixed-size row per layer, suitable for a compiled graph."""
    with torch.no_grad():
        rows = []
        for record in details.values():
            counts = histogram(record["ids"], EXPERTS, valid)
            extra = torch.stack(
                (
                    record["overflow"].float(),
                    record["work"].float(),
                    record["counts"].max().float(),
                    (record["shared_ms"] * valid).sum(),
                    (record["routed_ms"] * valid).sum(),
                    (record["margin"] * valid).sum(),
                    (record["probs"].amax(-1) * valid).sum(),
                )
            )
            rows.append(torch.cat((counts.float(), extra)))
        return torch.stack(rows) if rows else valid.new_zeros((0, EXPERTS + 7), dtype=torch.float32)
