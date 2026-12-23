"""Kora V1 primitives shared by all arena contenders. Layers are zero-based."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from v9_sink import attenuate, dense_sink, flex_lse_api

V, C = 16384, 1024
BOS, MISSING = V, V + 1


def cpu_reference(module, x):
    """Keep the CPU KV reference independent of prefill and decode tile widths.

    Small shape-dependent errors can change hard top-k choices or cross BF16
    rounding boundaries. Stabilize the sensitive gates and reductions only in
    CPU reference inference. Training and CUDA use their original precision.
    """
    return (
        not module.training
        and x.device.type == "cpu"
        and x.dtype == torch.float32
        and not torch.is_grad_enabled()
    )


def rounded_reference(module, x):
    return getattr(module, "_rounded_kv", False) and cpu_reference(module, x)


def gate_sigmoid(module, x):
    return x.double().sigmoid().float() if cpu_reference(module, x) else x.sigmoid()


def tile_bmm(module, a, b):
    if cpu_reference(module, a):
        return torch.bmm(a.double(), b.double()).float()
    return torch.bmm(a, b)


class Linear(nn.Linear):
    """Align the small CPU inference projections with the prefill GEMM path."""

    def forward(self, x):
        if self.out_features <= 16 and cpu_reference(self, x):
            bias = self.bias.double() if self.bias is not None else None
            return F.linear(x.double(), self.weight.double(), bias).float()
        if (
            not self.training
            and not torch.is_grad_enabled()
            and x.device.type == "cpu"
            and x.ndim == 3
            and x.size(0) == 1
            and x.size(1) < 16
        ):
            rows = x.size(1)
            tile = F.pad(x, (0, 0, 0, 16 - rows))
            return F.linear(tile, self.weight, self.bias)[:, :rows]
        return F.linear(x, self.weight, self.bias)


linear = F.linear


def norm(d):
    return nn.RMSNorm(d, eps=1e-5)


def tile_attention(q, k, v, is_causal, attn_mask):
    if q.size(1) != k.size(1):
        if q.is_cuda and is_causal:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        groups = q.size(1) // k.size(1)
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    if (
        q.device.type == "cpu"
        and q.dtype == torch.float32
        and q.size(0) == 1
        and not torch.is_grad_enabled()
    ):
        # Varying the prefix length changes the reduction tree. Accumulate in
        # double precision for batch-one CPU scoring, retaining FP32 KV state.
        return F.scaled_dot_product_attention(
            q.double(), k.double(), v.double(), is_causal=is_causal, attn_mask=attn_mask
        ).float()
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, attn_mask=attn_mask)


def history_ids(ids, cache):
    if cache is None:
        seq = F.pad(ids, (2, 0), value=MISSING)
    else:
        t = cache.pos
        cache.ids[:, t + 2 : t + 2 + ids.size(1)].copy_(ids)
        seq = cache.ids[:, t : t + ids.size(1) + 2]
    prev = seq[:, 1:-1].masked_fill(ids == BOS, MISSING)
    prev2 = seq[:, :-2].masked_fill((prev == BOS) | (prev == MISSING), MISSING)
    return prev2, prev


_SINGLE = object()


def document_mask(docs):
    col = torch.arange(docs.size(1), device=docs.device)
    return (col[:, None] >= col[None, :])[None] & (docs[:, :, None] == docs[:, None, :])


class FlexDocuments:
    """One compiled sparse GQA mask per packed window, including the draft reader."""

    def __init__(self, docs, block, run, run_lse):
        self.docs, self.block = docs, block
        self.run, self.run_lse = run, run_lse

    @staticmethod
    def layout(q, k, v):
        # Materialize the nonzero storage offset of V from unbind on CPU.
        if q.device.type == "cpu":
            return q.contiguous(), k.contiguous(), v.contiguous()
        return q, k, v

    def with_lse(self, q, k, v):
        if self.run_lse is None:
            raise RuntimeError("C1 requires a preselected LSE backend")
        return self.run_lse(*self.layout(q, k, v), self.block)

    def attend(self, q, k, v, sink=None):
        if sink is not None:
            a, z = self.with_lse(q, k, v)
            return attenuate(a, z, sink)
        return self.run(*self.layout(q, k, v), block_mask=self.block, enable_gqa=True)


def flex_builder(*, backend="inductor", with_sink=False):
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    # Keep the closure outside Dynamo. PyTorch 2.8 inspects the mask signature
    # and cannot trace inspect.signature on a nested function created in a graph.
    run_lse = None
    if with_sink:
        _, fn = flex_lse_api()
        run_lse = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
    make = torch.compile(create_block_mask, backend=backend, fullgraph=True, dynamic=False)
    run = torch.compile(flex_attention, backend=backend, fullgraph=True, dynamic=False)

    def pack(docs):
        b, t = docs.shape

        def same_doc(batch, head, q, k):
            # Block rounding can pass out-of-range tile indices.
            return (
                (q >= k)
                & (q < t)
                & (k < t)
                & (docs[batch, q.clamp_max(t - 1)] == docs[batch, k.clamp_max(t - 1)])
            )

        block = make(same_doc, B=b, H=None, Q_LEN=t, KV_LEN=t, device=str(docs.device))
        return FlexDocuments(docs, block, run, run_lse)

    return pack


def configure_attention(model, choice="auto", *, verify=True, batch=1):
    """Probe forward AND backward before using flex. Never probe an unsupported CPU backend."""
    if choice not in ("auto", "sdpa", "flex"):
        raise ValueError("unknown attention backend")
    model.pack_documents = None
    dev = model.emb.weight.device
    reason = None
    if choice != "sdpa" and dev.type == "cuda":
        try:
            pack = flex_builder(with_sink=model.has_sink)
            if verify:
                t = model.c.context
                docs = (torch.arange(t, device=dev, dtype=torch.int32) // max(1, t // 2))[None].repeat(
                    batch, 1
                )
                with torch.enable_grad():
                    q, k = [
                        torch.ones(
                            (batch, t, h, model.c.head),
                            device=dev,
                            dtype=torch.bfloat16,
                            requires_grad=True,
                        ).transpose(1, 2)
                        for h in (model.c.heads, model.c.kv)
                    ]
                    v = torch.ones(
                        (batch, t, 2, model.c.kv, model.c.head),
                        device=dev,
                        dtype=torch.bfloat16,
                        requires_grad=True,
                    )[:, :, 1].transpose(1, 2)
                    y = pack(docs).attend(q, k, v)
                    torch.autograd.grad(y.sum(), (q, k, v))
                    if not torch.isfinite(y).all():
                        raise ValueError("nonfinite flex output")
            model.pack_documents = pack
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            reason = f"{type(exc).__name__}: {str(exc)[:360]}"
    elif choice == "flex":
        reason = "compiled flex needs CUDA"
    return dict(attn="flex" if model.pack_documents else "sdpa", fallback=reason)


def masks(x, cache, isolated, pack=None):
    pos = 0 if cache is None else cache.pos
    ab = torch.arange(pos, pos + x.size(1), device=x.device)
    if cache is None and isolated is _SINGLE:
        # Only the host packer can establish the private sentinel.
        return ab[None, :].expand_as(x), None
    bos = x == BOS
    cuts = torch.where(bos, ab, 0).cummax(1).values
    if cache is None:
        docs = bos.cumsum(1, dtype=torch.int32)
        return ab - cuts, (pack(docs) if pack else document_mask(docs))
    if cache is not None:
        if pos:
            cuts = torch.maximum(cuts, cache.start)
        cache.update_cuts(cuts)
    width = pos + x.size(1)
    cols = torch.arange(width, device=x.device)
    return ab - cuts, (cols >= cuts[..., None]) & (cols <= ab[:, None])


def hash_ngram(x, modulus, salt):
    # x ends in a length-2 or length-3 dimension. Bound every intermediate.
    h = x[..., 0] ^ salt
    for j in range(1, x.shape[-1]):  # Two or three fixed hash coordinates, never time.
        h = (h * 1000003 + x[..., j] + 9176 * j) % 2147483647
    h = ((h ^ (h >> 16)) * 2246822519) % 2147483647
    return (h ^ (h >> 13)) % modulus


class Static(nn.Module):
    """Both hash tables are reused at the two injections. Missing history is distinct from BOS."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tables = nn.ModuleList(nn.Embedding(size, c.mem) for size in (c.bi, c.tri))
        self.gates = nn.ModuleList(Linear(c.d + 2 * c.mem, 1) for _ in c.static_layers)
        self.out = nn.ModuleList(Linear(2 * c.mem, c.d, bias=False) for _ in c.static_layers)
        for g in self.gates:
            nn.init.constant_(g.bias, -2.0)

    def forward(self, a, b, z):
        p = hash_ngram(torch.stack((b, z), -1), self.c.bi, 7639)
        q = hash_ngram(torch.stack((a, b, z), -1), self.c.tri, 9157)
        mem = torch.cat((self.tables[0](p), self.tables[1](q)), -1)
        if self.training:
            mem = mem * (torch.rand(len(z), 1, 1, device=z.device) >= self.c.dropout)
        return mem

    def inject(self, h, mem, index):
        gate = gate_sigmoid(self, self.gates[index](torch.cat((h, mem), -1)))
        return h + gate * self.out[index](mem)


class ContextStatic(Static):
    """Match normalized context to the same value that the gate injects."""

    def __init__(self, c):
        super().__init__(c)
        for gate in self.gates:
            nn.init.ones_(gate.weight[:, : c.d])

    def match_gate(self, h, v, mem, index):
        gate, d = self.gates[index], self.c.d
        with torch.autocast(h.device.type, enabled=False):
            q = F.rms_norm(h.float(), (d,), eps=1e-5)
            k = F.rms_norm(v.float(), (d,), eps=1e-5)
            features = torch.cat((q * k * (d**-0.5), mem.float()), -1)
            if cpu_reference(self, h):
                # The context gate remains FP32. Use the same dot product for
                # every row, including scalar decoding, independent of tile size.
                rows = features.view(-1, 1, features.size(-1))
                logits = torch.bmm(rows, gate.weight.float().T.expand(len(rows), -1, -1))
                logits = logits.view(*h.shape[:2], 1) + gate.bias.float()
                return torch.cat((logits, torch.zeros_like(logits)), -1).softmax(-1)[..., :1]
            return F.linear(features, gate.weight.float(), gate.bias.float()).sigmoid()

    def inject(self, h, mem, index):
        v = self.out[index](mem)
        return h + self.match_gate(h, v, mem, index) * v


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.sink = None
        self.pre, self.post = norm(c.d), norm(c.d)
        self.qn, self.kn = norm(c.head), norm(c.head)
        self.q = Linear(c.d, c.d, bias=False)
        self.kv = Linear(c.d, 2 * c.kv * c.head, bias=False)
        self.out = Linear(c.d, c.d, bias=False)
        self.up = Linear(c.d, 2 * c.ff, bias=False)
        self.down = Linear(c.ff, c.d, bias=False)
        for module in (self.out, self.down):
            nn.init.normal_(module.weight, std=0.02 / math.sqrt(2 * c.layers))

    @staticmethod
    def rotate(x, rope):
        a, b = x.chunk(2, -1)
        co, si = rope
        return torch.cat([a * co - b * si, b * co + a * si], -1).to(x.dtype)

    def attention(self, z, rope, allowed, cache, i, value0, route):
        c = self.c
        q = self.q(z).unflatten(-1, (c.heads, c.head))
        k, v = self.kv(z).unflatten(-1, (2, c.kv, c.head)).unbind(2)
        q = self.rotate(self.qn(q).to(v.dtype), rope).transpose(1, 2)
        k = self.rotate(self.kn(k).to(v.dtype), rope).transpose(1, 2)
        v = v.transpose(1, 2)
        if route is not None:
            v = route.mix_values(v, value0)
        elif i == 0 and hasattr(self, "hc"):
            # Only the Kora trunk consumes V0. Store just the current chunk.
            value0 = v
        if cache is not None:
            k, v = cache.store(i, k, v)
        elif rounded_reference(self, z):
            k, v = k.bfloat16().float(), v.bfloat16().float()
        if isinstance(allowed, FlexDocuments):
            a = allowed.attend(q, k, v, self.sink)
        elif self.sink is not None:
            a = dense_sink(q, k, v, self.sink, allowed)
        else:
            a = tile_attention(
                q,
                k,
                v,
                is_causal=allowed is None,
                attn_mask=None if allowed is None else allowed[:, None],
            )
        return a.transpose(1, 2), value0

    def mlp(self, z):
        gate, v = self.up(z).chunk(2, -1)
        activated = F.silu(gate.double()).float() if cpu_reference(self, gate) else F.silu(gate)
        return self.down(activated * v)

    def forward(self, h, rope, allowed, cache, i, value0=None, route=None):
        a, value0 = self.attention(self.pre(h), rope, allowed, cache, i, value0, route)
        z = h + self.out(a.flatten(2))
        return z + self.mlp(self.post(z)), value0


class DepthRoute(nn.Module):
    """One time-local read per block. The identity lane keeps a fixed prior as the bank grows."""

    def __init__(self, c):
        super().__init__()
        self.value_logits = nn.Parameter(torch.full((c.kv,), -2.0))
        self.query = nn.Parameter(torch.randn(c.d) * (0.1 / math.sqrt(c.d)))
        self.identity_logit = nn.Parameter(torch.tensor(3.5))

    def forward(self, x, bank):
        # bank[B,T,K,D]. Flatten only B and T. No softmax or normalization over tokens.
        with torch.autocast(x.device.type, enabled=False):
            b, t, k, d = bank.shape
            if cpu_reference(self, bank):
                score = linear(bank.double(), self.query.double()[None]).float().squeeze(-1)
            else:
                score = linear(bank, self.query[None]).squeeze(-1)
            null = (self.identity_logit + math.log(k)).expand(b, t, 1)
            weights = torch.cat((null, score), -1).softmax(-1)
            read = torch.bmm(weights[..., 1:].reshape(b * t, 1, k), bank.reshape(b * t, k, d)).view(
                b, t, d
            )
            scale = (x.float().square().mean(-1, keepdim=True) + 1e-5).sqrt()
            routed = x * weights[..., :1] + scale * read
        return routed, weights.detach()


class PrefixRouting:
    """Lazy, batch-one FP32 address reference. No extra persistent KV or teacher tokens."""

    def __init__(self, model, ids, cache):
        self.model, self.ids, self.cache = model, ids, cache
        self.addresses = None

    @torch.no_grad()
    def resolve(self, layer, candidate, close):
        if not close.any():
            return candidate
        if self.addresses is None:
            start = self.cache.pos if self.cache is not None else 0
            end = start + self.ids.size(1)
            prefix = self.ids if self.cache is None else self.cache.ids[:, 2 : end + 2]
            # Use the same top-4 on a canonical shape. All extra positions
            # are BOS and are causally masked. Never run the LM head or pointer here.
            prefix = prefix[:, : self.model.c.context]
            padded = F.pad(prefix, (0, self.model.c.context - prefix.size(1)), value=BOS)
            _, info = self.model.features(padded, addresses_only=True)
            self.addresses = {
                name: item["slots"][:, start:end].squeeze(0).transpose(0, 1).contiguous()
                for name, item in info["semantic"].items()
            }
        ref = self.addresses[layer]
        return torch.where(close, ref, candidate)


@torch.no_grad()
def commit_readers(readers, slots, valid, shared):
    """Each reader commits once from one snapshot, with 1/4 pooled load for the shared bank."""
    if not readers or not all(r.training for r in readers.values()):
        return
    if not shared:
        for name, reader in readers.items():
            reader.after_step(slots[name], valid)
        return
    usage = {name: reader.usage(slots[name], valid) for name, reader in readers.items()}
    pooled = tuple(torch.stack([pair[j] for pair, _ in usage.values()]).mean(0) for j in (0, 1))
    for name, reader in readers.items():
        counts, denom = usage[name]
        reader.commit(
            tuple(
                0.75 * local + 0.25 * all_reads for local, all_reads in zip(counts, pooled, strict=True)
            ),
            denom,
        )


def masked_attention(scores, legal):
    # No softmax(-inf, ..., -inf). The all-empty row is exactly zero including its gradient.
    return scores.masked_fill(~legal, torch.finfo(scores.dtype).min).softmax(-1) * legal


class Witness(nn.Module):
    """T4. Transfer a one-step alignment only if the next observed symbol confirmed it."""

    def __init__(self):
        super().__init__()
        self.credit = nn.Parameter(torch.tensor(0.6))
        self.trust = nn.Parameter(torch.tensor(0.35))

    def forward(self, score, legal, confirmed, cache):
        # a0 is the *unmodified* pointer. One diagonal shift is fully parallel in training.
        raw = masked_attention(score, legal)
        if cache is None or not cache.pos:
            before = raw.new_zeros(raw.shape[0], 1, raw.size(-1))
        else:
            before = F.pad(cache.last_alignment, (0, raw.size(-1) - cache.pos))
        if cache is not None:
            cache.save_alignment(raw)
        previous = torch.cat((before, raw[:, :-1]), 1)
        diagonal = F.pad(previous[:, :, :-1], (1, 0))
        # n is the number of eligible sources in the preceding row of this document.
        n = (legal.sum(-1, keepdim=True).float() - 1.0).clamp_min(0.0)
        hit = legal & confirmed
        ratio = n * diagonal
        local = (torch.log1p(ratio) - math.log(2.0)).clamp(max=3.0) * hit
        # A unit pseudo-count shrinks accidental hits. Uniform attention gives zero lift.
        lift = (torch.log1p((ratio * hit).sum(-1)) - torch.log1p(hit.sum(-1).float())).clamp(-3.0, 3.0)
        return score + self.credit * local, self.trust * lift, lift


class CopyDoc(nn.Module):
    """Single source alignment with Witness and detached confidence."""

    def __init__(self, c):
        super().__init__()
        self.guard = True
        self.heads = 1
        self.dv = 64
        d = c.d
        self.q = Linear(d, 64, bias=False)
        self.k = Linear(d, 64, bias=False)
        self.v = Linear(d, self.dv, bias=False)
        self.qn, self.kn = norm(64), norm(64)
        self.log_scale = nn.Parameter(torch.tensor(0.0))
        self.beta1 = nn.Parameter(torch.tensor(1.5))
        self.beta2 = nn.Parameter(torch.tensor(2.0))
        self.gate = Linear(c.d + 65, 1)
        nn.init.normal_(self.gate.weight, std=0.01)
        nn.init.constant_(self.gate.bias, -2.0)
        self.dropout = c.pointer_dropout
        self.witness = Witness()
        self.confidence = nn.Parameter(torch.tensor(-0.35))

    def scale(self):
        return self.log_scale.clamp(math.log(0.125), math.log(4.0)).exp()

    def forward(self, h, x, prev2, prev, allowed, cache):
        z = h
        q = self.qn(self.q(z).float())
        key = self.kn(self.k(z).float())
        v = self.v(z)
        tail = None if cache is None else cache.last_key
        if tail is None:
            tail = torch.zeros_like(key[:, :1])
        k = torch.cat((tail, key[:, :-1]), 1)
        src, p1, p2 = x, prev, prev2
        start = 0
        if cache is not None:
            take = x.size(1)
            start, end = cache.pos, cache.pos + take
            cache.save_key(key)
            kk, vv = cache.copy_kv.unbind()
            # BOS is never a legal source. Erase its shifted key as well so
            # compaction cannot retain a previous document's unused key.
            kk[:, start:end].copy_(k[:, :take].masked_fill((x[:, :take] == BOS)[..., None], 0.0))
            vv[:, start:end, : v.size(-1)].copy_(v[:, :take])
            width = end
            k, v = kk[:, :width].to(k.dtype), vv[:, :width, : v.size(-1)].to(v.dtype)
            src, p1, p2 = cache.ids[:, 2 : width + 2], cache.ids[:, 1 : width + 1], cache.ids[:, :width]
        elif rounded_reference(self, h):
            k, v = k.bfloat16().float(), v.bfloat16().float()
        if isinstance(allowed, FlexDocuments):
            # Only the pointer needs all B*T*T source comparisons. Never used by GQA.
            allowed = document_mask(allowed.docs)
        if allowed is None:
            col = torch.arange(x.size(1), device=x.device)
            allowed = (col[None, :] <= col[:, None])[None]
        legal = (
            allowed
            & ((src != BOS) & (src != MISSING) & (p1 != MISSING))[:, None, :]
            & (x != BOS)[:, :, None]
        )
        same = (x[:, :, None] == p1[:, None, :]) & ((p1 != BOS) & (p1 != MISSING))[:, None, :]
        two = same & (prev[:, :, None] == p2[:, None, :]) & (p2 != MISSING)[:, None, :]
        score = tile_bmm(self, q, k[..., :64].transpose(1, 2)).float() * (self.scale() / 8.0)
        score = score + self.beta1 * same + self.beta2 * two
        extra = 0.0
        detail = {}
        if self.witness is not None:
            score, extra, lift = self.witness(score, legal, same & (p2 != MISSING)[:, None, :], cache)
            detail["lift"] = lift.detach()
        present = legal.any(-1)

        def read(scores, values):
            att = masked_attention(scores, legal)
            high = (
                scores.masked_fill(~legal, torch.finfo(scores.dtype).min)
                .amax(-1)
                .masked_fill(~present, 0.0)
            )
            return att, tile_bmm(self, att, values).float(), high

        alpha, ctx, peak = read(score, v[..., : self.dv])
        gate = self.gate(torch.cat((h, ctx, peak[..., None]), -1)).float().squeeze(-1) + extra
        if self.training and self.dropout:
            present = present & (torch.rand(gate.shape, device=x.device) >= self.dropout)
        if self.guard:
            detail.update(guard_weight=self.confidence, pre_gate=gate)
        lam = torch.where(present, gate.sigmoid(), 0.0)
        return dict(alpha=alpha, src=src, lam=lam, gate_logit=gate, enabled=present, **detail)


def apply_confidence(pointer, confidence, positions=None):
    """The extra scalar is the last gate coefficient, separated to reuse the original projection."""
    if positions is None:
        gate, enabled = pointer["gate_logit"], pointer["enabled"]
    else:
        gate, enabled = pointer["gate_logit"][positions], pointer["enabled"][positions]
    if "guard_weight" in pointer:
        value = confidence.detach().clamp(-12.0, 0.0)
        initial = pointer["pre_gate"] if positions is None else pointer["pre_gate"][positions]
        gate = initial + pointer["guard_weight"] * ((value + 3.0) / 3.0)
        if positions is None:
            pointer["log_p_max"] = value
    lam = torch.where(enabled, gate.sigmoid(), 0.0)
    if positions is None:
        pointer.update(gate_logit=gate, lam=lam)
    return gate, enabled, lam


def target_mass(pointer, y):
    """Return only P_copy(y). O(B*T) output, O(B*T*S) comparisons, no V-sized copy tensor."""
    return (pointer["alpha"] * (pointer["src"][:, None, :] == y[:, :, None])).sum(-1)


def mix_nll(base_nll, mass, gate_logit, enabled):
    """Stable normalized mixture. An impossible branch has zero derivative, never log(0)."""
    nonzero = (mass > 0) & enabled
    safe = torch.where(nonzero, mass, 1.0)
    lm = -base_nll + torch.where(enabled, F.logsigmoid(-gate_logit), 0.0)
    copy = (F.logsigmoid(gate_logit) + safe.log()).masked_fill(~nonzero, -torch.inf)
    return -torch.logaddexp(lm, copy)


def _head_tile(hidden, weight, labels, confidence, z_loss=0.0):
    # Under autocast only the matrix product may be BF16. The normalization,
    # supervised log probabilities and detached top-1 statistic are always FP32.
    logits = F.linear(hidden, weight).float()
    lp = logits.log_softmax(-1)
    nll = F.nll_loss(lp, labels, ignore_index=-100, reduction="none")
    # max(log_softmax) == max_logit - logsumexp. Reuse that reduction.
    peak = lp.detach().amax(-1) if confidence else None
    z = (
        (logits.logsumexp(-1).square() * z_loss).masked_fill(labels < 0, 0.0)
        if z_loss
        else torch.zeros_like(nll)
    )
    return nll, peak, z


def chunked_ce(hidden, weight, labels, chunk=512, confidence=True, *, z_loss=None):
    """Only hidden slices, tied weight references and labels survive to recomputation."""
    if not 1 <= chunk <= 2048 or hidden.shape[:-1] != labels.shape or not labels.numel():
        raise ValueError("invalid chunk or label shape")
    h, y = hidden.flatten(0, -2), labels.reshape(-1)
    losses, peaks, penalties = [], [], []
    for start in range(0, y.numel(), chunk):
        args = (h[start : start + chunk], weight, y[start : start + chunk], confidence, z_loss or 0.0)
        if torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad):
            ce, peak, penalty = checkpoint(
                _head_tile, *args, use_reentrant=False, preserve_rng_state=False
            )
        else:
            ce, peak, penalty = _head_tile(*args)
        losses.append(ce)
        if z_loss is not None:
            penalties.append(penalty)
        if confidence:
            peaks.append(peak)
    result = (
        torch.cat(losses).view_as(labels),
        torch.cat(peaks).view_as(labels) if confidence else None,
    )
    return (*result, torch.cat(penalties).view_as(labels)) if z_loss is not None else result


def chunked_loss_ce(hidden, weight, labels, chunk_tokens=512, *, z_loss=0.0):
    ce, _, z = chunked_ce(hidden, weight, labels, chunk_tokens, False, z_loss=z_loss)
    return (ce.sum() + z.sum()) / (labels >= 0).sum().clamp_min(1)


def likelihood(hidden, weight, y, pointer=None, chunk=512, *, z_loss=None):
    # The gate and source scores remain outside the checkpoint. Gradients reach
    # both branches, while masked query positions have no direct output gradient.
    guard = pointer is not None and "guard_weight" in pointer
    base, peak, z = chunked_ce(hidden, weight, y, chunk, guard, z_loss=z_loss or 0.0)
    if pointer is None:
        return (base, base, z) if z_loss is not None else (base, base)
    if guard:
        apply_confidence(pointer, peak)
    mass = target_mass(pointer, y)
    pointer["target_mass"] = mass.detach()
    mixed = mix_nll(base, mass, pointer["gate_logit"], pointer["enabled"])
    pair = (mixed.masked_fill(y < 0, 0.0), base)
    return (*pair, z) if z_loss is not None else pair


def full_probs(logits, pointer, copy_factor=None):
    lm = logits.float().softmax(-1)
    if pointer is None:
        return lm
    if "guard_weight" in pointer:
        apply_confidence(pointer, lm.detach().amax(-1).clamp_min(1e-30).log())
    alpha, lam = pointer["alpha"], pointer["lam"].unsqueeze(-1)
    if copy_factor is not None:
        lam = lam * copy_factor
    idx = pointer["src"].clamp_max(lm.size(-1) - 1)[:, None, :].expand_as(alpha)
    return (lm * (1.0 - lam)).scatter_add(-1, idx, lam * alpha)


class MTP(nn.Module):
    """At position s, fuse h_(s-1) with the known x_s, then predict y_s=x_(s+1)."""

    def __init__(self, c):
        super().__init__()
        self.hn, self.en = norm(c.d), norm(c.d)
        self.fuse = Linear(2 * c.d, c.d, bias=False)
        self.block = Block(c)
        self.final = norm(c.d)

    def inputs(self, previous, embedding, ids):
        # Never bring the preceding document's final state across a BOS.
        previous = previous.masked_fill((ids == BOS)[..., None], 0.0)
        return self.fuse(torch.cat((self.hn(previous), self.en(embedding)), -1))

    def forward(self, h, x, model, isolated=None, prepared=None):
        previous = F.pad(h[:, :-1], (0, 0, 1, 0))
        z = self.inputs(previous, model.emb(x), x)
        rel, allowed = prepared if prepared is not None else masks(x, None, isolated)
        rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
        out, _ = self.block(z, rope, allowed, None, 0)
        return self.final(out)
