"""Batched FP32 Kora decoding, bounded KoraFlash history and exact k=1 correction."""

from __future__ import annotations

from dataclasses import dataclass

from posttrain_common import BOS, END, EOS, autocast_ctx
import torch
import torch.nn.functional as F

from model_510m import EPS, document_layout, ops, rotate
from policy_math import (PointerRows, entropy, pointer_projections, policy_law, route_trace,
                         terminal, trace_tensor)


class KVCache:
    """One lane per row. Prefill in parallel, then consume only new inputs.

    A fourth stored Canon row and a 257th draft row permit replacing the last
    trial token without replaying the prompt or exposing unverified KV.
    """

    def __init__(self, policy, batch, capacity, *, speculative=False):
        self.model, self.flash = policy.model, policy.flash if speculative else None
        self.precision = getattr(policy, "precision", "fp32")
        c, device = self.model.c, policy.device
        if self.model.training or not 1 <= capacity <= c.context or batch < 1:
            raise ValueError("Invalid cache size or stochastic policy")
        if speculative and self.flash is None:
            raise ValueError("Explicit speculation requires a bound KoraFlash sidecar")
        kv_dtype = torch.bfloat16 if (device.type == "cuda" and self.precision == "bf16") else torch.float32
        self.capacity, self.length = capacity, 0
        self.ids = torch.empty(batch, capacity, dtype=torch.long, device=device)
        self.h = torch.empty(batch, capacity, c.d, device=device)
        self.routes = torch.empty(batch, capacity, len(c.sites), 2, dtype=torch.int16, device=device)
        self.projections = [torch.empty(batch, capacity, *shape, device=device)
                            for shape in ((2, 32), (2, 32), (2, 32), (4,))]
        self.kv = [torch.empty(2, batch, c.kv, capacity, c.head, dtype=kv_dtype, device=device)
                   for _ in self.model.layers]
        self.canon = {}
        self.history = None

    def _conv(self, block, index, branch, z, rel):
        site = (index, branch)
        prefix = self.canon.get(site)
        if prefix is None:
            prefix = z.new_zeros(len(z), 3, z.size(-1))
        rows = torch.cat((prefix[:, -3:], z), 1)
        self.canon[site] = rows[:, -4:].clone()
        w = block.canon[branch].weight.float()
        output = z.float() * w[0]
        for lag in (1, 2, 3):
            previous = rows[:, 3 - lag:3 - lag + z.size(1)].float()
            output = output + torch.where(rel[..., None] >= lag, previous, 0.) * w[lag]
        return output.to(z.dtype)

    def _attention(self, block, index, z, rope, mask, value0, value_logits, end):
        c = self.model.c
        q = block.q(z).unflatten(-1, (c.heads, c.head))
        k, v = block.kv(z).unflatten(-1, (2, c.kv, c.head)).unbind(2)
        q = rotate(block.qn(q.float()).to(v.dtype), rope).transpose(1, 2)
        k = rotate(block.kn(k.float()).to(v.dtype), rope).transpose(1, 2)
        v = v.transpose(1, 2)
        if value0 is None:
            value0 = v
        else:
            v = torch.lerp(v, value0, value_logits.sigmoid().to(v.dtype).view(1, -1, 1, 1))
        keys, values = self.kv[index].unbind(0)
        keys[:, :, self.length:end] = k.to(keys.dtype)
        values[:, :, self.length:end] = v.to(values.dtype)
        kk = keys[:, :, :end].to(q.dtype)
        vv = values[:, :, :end].to(q.dtype)
        if mask is None:
            out = F.scaled_dot_product_attention(q, kk, vv, is_causal=True, enable_gqa=True)
        else:
            copies = c.heads // c.kv
            out = F.scaled_dot_product_attention(q, kk.repeat_interleave(copies, 1),
                                                 vv.repeat_interleave(copies, 1),
                                                 attn_mask=mask)
        return out.transpose(1, 2), value0

    @torch.no_grad()
    def append(self, ids, *, last_only=False):
        model, c = self.model, self.model.c
        start, end = self.length, self.length + ids.size(1)
        if end > self.capacity or not ids.size(1) or ids.size(0) != len(self.ids):
            raise ValueError("Cache overflow or invalid input tile")
        self.ids[:, start:end] = ids
        prefix = self.ids[:, :end]
        docs, positions, prev2, prev = document_layout(prefix, c.vocab)
        rel = positions[:, start:]
        rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
        single_doc_prefill = (ids.is_cuda and start == 0 and end >= 128
                              and bool((docs[:, 0] == docs[:, -1]).all()))
        if single_doc_prefill:
            mask = None
        else:
            causal = torch.arange(start, end, device=ids.device)[:, None] >= torch.arange(end, device=ids.device)
            mask = (causal[None] & (docs[:, start:, None] == docs[:, None, :]))[:, None]
        valid = ids != BOS
        with autocast_ctx(ids.device, self.precision):
            embedding = model.emb(ids)
            delta = 0.05 * embedding.roll(c.d // 2, -1)
            streams = torch.stack((embedding + delta, embedding - delta), -2)
            mem = model.memory(prev2[:, start:], prev[:, start:], ids)
            anchors = []
            anchor_bank = value0 = None
            with route_trace(model) as trace:
                for i, block in enumerate(model.layers):
                    x0, x1 = streams.unbind(-2)
                    before = h = 0.6 * x0 + 0.4 * x1
                    if i % c.depth_stride == 0:
                        anchors.append(F.rms_norm(h.float(), (c.d,), eps=EPS))
                        anchor_bank = torch.stack(anchors, -2)
                    value_logits = None
                    if i:
                        route = model.depth[str(i)]
                        h = route(h, anchor_bank)
                        value_logits = route.value_logits
                    if i in c.static_layers:
                        h = model.memory.inject(h, mem, c.static_layers.index(i))
                    if i in c.readers:
                        h = model.semantic[str(i)](h, model.bank, valid, False)[0]
                    streams = streams + (h - before).unsqueeze(-2)
                    bf16_fast = (c.blackwell_triton and ids.is_cuda
                                 and torch.is_autocast_enabled("cuda")
                                 and torch.get_autocast_dtype("cuda") == torch.bfloat16)
                    if c.blackwell_triton and ids.is_cuda and ops.HAS_TRITON:
                        pre_h, controls = ops.triton_hc_read_rms(
                            streams, block.hc[0].proj.weight, block.pre.weight, eps=EPS, out_bf16=bf16_fast
                        )
                    else:
                        h, controls = block.hc[0](streams)
                        pre_h = block.pre(h)
                    z = self._conv(block, i, 0, pre_h, rel)
                    out, value0 = self._attention(block, i, z, rope, mask, value0, value_logits, end)
                    out = out * block.output_gate(z).sigmoid().unsqueeze(-1)
                    att_out = block.out(out.flatten(2))
                    if c.blackwell_triton and ids.is_cuda and ops.HAS_TRITON:
                        streams, post_h, controls = ops.triton_hc_write_read_rms(
                            streams, controls, att_out, block.hc[1].proj.weight, block.post.weight,
                            eps=EPS, out_bf16=bf16_fast,
                        )
                    else:
                        streams = block.hc[0].write(streams, controls, att_out)
                        h, controls = block.hc[1](streams)
                        post_h = block.post(h)
                    z = self._conv(block, i, 1, post_h, rel)
                    delta = block.mlp(z)
                    if block.experts is not None:
                        delta = delta.float() + block.experts(z, valid)[0]
                    streams = block.hc[1].write(streams, controls, delta)
            self.routes[:, start:end] = trace_tensor(trace, ids)
            x0, x1 = streams.unbind(-2)
            h = model.backout_beta * x0 + (1 - model.backout_beta) * x1
            rho = (h.square().mean(-1, keepdim=True) + EPS).sqrt()
            h = model.final(h - rho * (model.backout_lam[:, None] * anchor_bank[..., 1:4, :]).sum(-2))
            self.h[:, start:end] = h.float()
            for cache, part in zip(self.projections, pointer_projections(model.pointer, h), strict=True):
                cache[:, start:end] = part
            if self.flash is not None:
                width = self.flash.history + 1
                added = self.flash.project(anchor_bank[:, -width:], rel[:, -width:])
                if self.history is not None:
                    added = tuple(torch.cat((old, new), 1)[:, -width:].clone()
                                  for old, new in zip(self.history, added, strict=True))
                self.history = added
        self.length = end
        self.next_rel = rel[:, -1] + 1
        info = dict(prev=prev, prev2=prev2, docs=docs)
        rows = PointerRows(model, prefix, self.h[:, :end], info, [x[:, :end] for x in self.projections])
        cols = torch.arange(end - 1 if last_only else start, end, device=ids.device)
        return rows.logp(cols)

    @torch.no_grad()
    def propose(self, pending):
        if self.history is None:
            raise ValueError("No committed draft history")
        rel = self.next_rel.masked_fill(pending.eq(BOS), 0)
        history = tuple(t[:, -self.flash.history:] for t in self.history)
        with autocast_ctx(pending.device, self.precision):
            return self.flash.pending(self.model.emb.weight, pending, rel, history).log_softmax(-1)

    @torch.no_grad()
    def replace_last(self, token):
        if self.length < 2:
            raise ValueError("Replacing a proposal requires a committed anchor")
        self.length -= 1
        self.canon = {key: value[:, :-1] for key, value in self.canon.items()}
        if self.history is not None:
            self.history = tuple(t[:, :-1] for t in self.history)
        return self.append(token[:, None])[:, 0]


@dataclass
class Rollout:
    prompt: torch.Tensor
    ids: torch.Tensor
    mask: torch.Tensor
    logp: torch.Tensor
    entropy: torch.Tensor
    routes: torch.Tensor
    drafted: int
    accepted: int

    def texts(self, codec):
        result = []
        for row, live in zip(self.ids.tolist(), self.mask.tolist(), strict=True):
            result.append(codec.decode([t for t, keep in zip(row, live, strict=True)
                                        if keep and t not in (EOS, END)]))
        return result


def choose(logp, greedy):
    return logp.argmax(-1) if greedy else torch.multinomial(logp.exp(), 1).squeeze(1)


def resolve(logp, logq, proposal, greedy):
    """Use p/q acceptance and the positive residual. Never score under q."""
    if greedy:
        target = logp.argmax(-1)
        return target, proposal.eq(target)
    index = proposal[:, None]
    log_ratio = (logp.gather(1, index) - logq.gather(1, index)).squeeze(1)
    accept = torch.rand_like(log_ratio).log() < log_ratio.clamp_max(0)
    result = proposal.clone()
    if not bool(accept.all()):
        residual = (logp[~accept].double().exp() - logq[~accept].double().exp()).clamp_min(0.)
        result[~accept] = torch.multinomial(residual, 1).squeeze(1)
    return result, accept


@torch.no_grad()
def generate(policy, prompt, max_tokens, *, greedy=False, temperature=1., allowed=None, speculative=False):
    """Generate an equal-prompt-length batch. Stop IDs count once in the old-policy log."""
    if (prompt.ndim != 2 or not prompt.size(1) or not bool(prompt[:, 0].eq(BOS).all())
            or max_tokens < 1 or prompt.size(1) + max_tokens > policy.model.c.context):
        raise ValueError("Need a BOS-prefixed, in-context prompt with room for generation")
    policy.model.eval()
    cache = KVCache(policy, len(prompt), prompt.size(1) + max_tokens, speculative=speculative)
    law = lambda z: policy_law(z, temperature, allowed)
    current = law(cache.append(prompt, last_only=True)[:, 0])
    active = torch.ones(len(prompt), dtype=torch.bool, device=prompt.device)
    tokens, masks, scores, entropies = [], [], [], []
    drafted = accepted = 0

    def record(token, distribution):
        nonlocal active
        masks.append(active)
        tokens.append(token.masked_fill(~active, EOS))
        scores.append(distribution.gather(-1, token[:, None]).squeeze(1).masked_fill(~active, 0.))
        entropies.append(entropy(distribution).masked_fill(~active, 0.))
        active = active & ~terminal(token)
        return tokens[-1]

    while len(tokens) < max_tokens and bool(active.any()):
        pending = record(choose(current, greedy), current)
        if len(tokens) == max_tokens or not bool(active.any()):
            break
        if not speculative:
            current = law(cache.append(pending[:, None])[:, 0])
            continue
        q = law(cache.propose(pending))
        proposal = choose(q, greedy)
        verified = law(cache.append(torch.stack((pending, proposal), 1)))
        actual, keep = resolve(verified[:, 0], q, proposal, greedy)
        prev_active = active
        drafted += int(prev_active.sum())
        accepted += int((prev_active & keep).sum())
        actual = record(actual, verified[:, 0])
        if len(tokens) == max_tokens or not bool(active.any()):
            break
        current = verified[:, 1] if bool((keep | ~prev_active).all()) else law(cache.replace_last(actual))
    ids = torch.stack(tokens, 1)
    # Include prefill in replay validation. The last sampled ID needs no forward.
    routes = cache.routes[:, :prompt.size(1) - 1 + ids.size(1)].clone()
    return Rollout(prompt, ids, torch.stack(masks, 1), torch.stack(scores, 1),
                   torch.stack(entropies, 1), routes, drafted, accepted)
