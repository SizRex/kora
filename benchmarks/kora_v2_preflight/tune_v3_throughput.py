"""3-min G4 Blackwell throughput sweep on Kora v3 Sparse 510M-A160M MoE.

Tests saturating 95 GB VRAM (micro_b=4, 8, 16 at 4K; micro_b=2, 4, 8 at 8K),
SWA-512 vs SWA-1024, and Single-Pass mHC4 vs mHC2 at 131,072 tok/step!
"""

from __future__ import annotations

import gc
import json
import sys
import time

sys.path.insert(0, "/content")
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

ALIGN = 16
VOCAB = 32768
D = 768
HEADS = 12
KV_HEADS = 4
HEAD_DIM = 64
FAST_QUINTIC = (3.4445, -4.7750, 2.0315)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), w, eps)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot, pas = x[..., :32], x[..., 32:]
    a, b = rot[..., :16], rot[..., 16:]
    return torch.cat((a * cos - b * sin, b * cos + a * sin, pas), dim=-1)


def precompute_rope(seq_len: int, device: torch.device, base: float = 500000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, 32, 2, device=device, dtype=torch.float32) / 32.0))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().bfloat16()[None, None, :, :], freqs.sin().bfloat16()[None, None, :, :]


def grouped_relu2_moe(x: torch.Tensor, ids: torch.Tensor, up: torch.Tensor, down: torch.Tensor):
    flat = ids.reshape(-1)
    experts = up.size(0)
    k = ids.size(-1)
    counts = flat.new_zeros(experts).scatter_add_(0, flat, torch.ones_like(flat))
    order = torch.argsort(flat, stable=True)
    which = flat.index_select(0, order)
    starts = counts.cumsum(0) - counts
    rank = torch.arange(flat.numel(), device=ids.device) - starts.index_select(0, which)
    rows = x.index_select(0, order // k).bfloat16()
    sizes = ((counts + ALIGN - 1) // ALIGN).clamp_min(1) * ALIGN
    ends = sizes.cumsum(0).to(torch.int32)
    pos = (ends - sizes).index_select(0, which) + rank
    extent = ((len(which) + ALIGN - 1) // ALIGN) * ALIGN + (experts + 1) * ALIGN
    with torch.autocast(x.device.type, enabled=False):
        packed = rows.new_zeros(extent, rows.size(1)).index_copy(0, pos, rows)
        mask = torch.arange(extent, device=x.device)[:, None] < ends[-1]
        a = F.grouped_mm(packed, up.bfloat16().mT, offs=ends)
        hidden = F.relu(torch.where(mask, a, 0.0)).square().contiguous()
        out = F.grouped_mm(hidden, down.bfloat16().mT, offs=ends)
        selected = out.index_select(0, pos)
    return torch.zeros_like(selected).index_copy(0, order, selected).view(-1, k, x.size(-1))


class CanonConv(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel_size=4, padding=3, groups=d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.transpose(1, 2))[..., : x.size(1)].transpose(1, 2)


class SparseBlock(nn.Module):
    def __init__(self, d: int, ff_width: int, *, is_moe: bool, is_global: bool):
        super().__init__()
        self.is_moe = is_moe
        self.is_global = is_global
        self.mhc_a = nn.Linear(d, 6, bias=True)
        self.mhc_f = nn.Linear(d, 6, bias=True)
        self.norm1 = nn.Parameter(torch.ones(d))
        self.canon1 = CanonConv(d)
        self.q = nn.Linear(d, HEADS * HEAD_DIM, bias=False)
        self.kv = nn.Linear(d, 2 * KV_HEADS * HEAD_DIM, bias=False)
        self.q_norm = nn.Parameter(torch.ones(HEAD_DIM))
        self.k_norm = nn.Parameter(torch.ones(HEAD_DIM))
        self.attn_gate = nn.Linear(d, HEADS, bias=False)
        self.out = nn.Linear(HEADS * HEAD_DIM, d, bias=False)
        self.norm2 = nn.Parameter(torch.ones(d))
        self.canon2 = CanonConv(d)
        self.up = nn.Linear(d, ff_width, bias=False)
        self.down = nn.Linear(ff_width, d, bias=False)
        if is_moe:
            self.router = nn.Linear(d, 24, bias=False)
            self.exp_up = nn.Parameter(torch.empty(24, 864, d))
            self.exp_down = nn.Parameter(torch.empty(24, d, 864))
            nn.init.normal_(self.exp_up, std=0.02)
            nn.init.normal_(self.exp_down, std=0.02)
            self.register_buffer("bias", torch.zeros(24))

    def _mhc_step(self, streams: torch.Tensor, proj: nn.Linear, fn):
        mean_x = 0.5 * (streams[:, :, 0] + streams[:, :, 1])
        ctrl = proj(mean_x)
        r_w = torch.sigmoid(ctrl[..., :2])
        r_w = r_w / r_w.sum(-1, keepdim=True).clamp_min(1e-6)
        w_w = 2.0 * torch.sigmoid(ctrl[..., 2:4])
        p = torch.sigmoid(ctrl[..., 4:5])
        inp = r_w[..., 0:1] * streams[:, :, 0] + r_w[..., 1:2] * streams[:, :, 1]
        y = fn(inp)
        s0 = p * streams[:, :, 0] + (1.0 - p) * streams[:, :, 1] + w_w[..., 0:1] * y
        s1 = (1.0 - p) * streams[:, :, 0] + p * streams[:, :, 1] + w_w[..., 1:2] * y
        return torch.stack((s0, s1), dim=2)

    def forward(self, streams, cos, sin, mg, ml):
        def attn_fn(x):
            z = self.canon1(rms_norm(x, self.norm1))
            b, t, _ = z.shape
            q = self.q(z).view(b, t, HEADS, HEAD_DIM).transpose(1, 2)
            kv = self.kv(z).view(b, t, 2, KV_HEADS, HEAD_DIM)
            k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
            q = apply_partial_rope(rms_norm(q, self.q_norm), cos, sin)
            k = apply_partial_rope(rms_norm(k, self.k_norm), cos, sin)
            y = flex_attention(q, k, v, block_mask=(mg if self.is_global else ml), enable_gqa=True)
            gate = torch.sigmoid(self.attn_gate(z)).transpose(1, 2).unsqueeze(-1)
            return self.out((y * gate).transpose(1, 2).reshape(b, t, D))

        streams = self._mhc_step(streams, self.mhc_a, attn_fn)

        def ffn_fn(x):
            z = self.canon2(rms_norm(x, self.norm2))
            shared = self.down(F.relu(self.up(z)).square())
            if not self.is_moe:
                return shared
            flat = z.reshape(-1, D)
            with torch.autocast(z.device.type, enabled=False):
                logits = F.linear(flat.float(), self.router.weight.float())
                adj = logits.detach() + self.bias
                first = adj.argmax(-1, keepdim=True)
                rem = adj.scatter(-1, first, -torch.inf)
                second = rem.argmax(-1, keepdim=True)
                ids = torch.cat((first, second), -1)
                prob = logits.gather(-1, ids).softmax(-1)
            vals = grouped_relu2_moe(flat, ids, self.exp_up, self.exp_down)
            routed = (2.0 * (prob.unsqueeze(-1) * vals.float()).sum(1)).to(shared.dtype).view_as(shared)
            return shared + routed

        return self._mhc_step(streams, self.mhc_f, ffn_fn)


class SparseV3(nn.Module):
    def __init__(self, swa_3to1: bool = True):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.engram1 = nn.Embedding(262144, 64)
        self.engram2 = nn.Embedding(131072, 64)
        self.engram_p1 = nn.Linear(64, D, bias=False)
        self.engram_p2 = nn.Linear(64, D, bias=False)
        self.sem_vals = nn.Embedding(4 * 128 * 128, 128)
        self.sem_q = nn.ModuleList([nn.Linear(D, 256, bias=False) for _ in range(3)])
        self.sem_o = nn.ModuleList([nn.Linear(512, D, bias=False) for _ in range(3)])
        self.engram_sites = {1: 0, 10: 1}
        self.sem_sites = {3: 0, 7: 1, 10: 2}
        self.layers = nn.ModuleList(
            [
                SparseBlock(D, 3168 if i < 2 else 1440, is_moe=(i >= 2), is_global=(not swa_3to1 or (i + 1) % 4 == 0 or i == 13))
                for i in range(14)
            ]
        )
        self.final_norm = nn.Parameter(torch.ones(D))
        self.copy_q = nn.Linear(D, 64, bias=False)
        self.copy_k = nn.Linear(D, 64, bias=False)

    def forward_loss(self, ids, cos, sin, mg, ml):
        x = self.emb(ids)
        streams = torch.stack((x, x), dim=2)
        h1 = (ids * 2654435761) & 262143
        h2 = (ids * 2246822519) & 131071
        for i, layer in enumerate(self.layers):
            if i in self.engram_sites:
                idx = self.engram_sites[i]
                eg = self.engram_p1(self.engram1(h1)) if idx == 0 else self.engram_p2(self.engram2(h2))
                streams = streams + 0.1 * eg.unsqueeze(2)
            if i in self.sem_sites:
                sidx = self.sem_sites[i]
                hx = 0.6 * streams[:, :, 0] + 0.4 * streams[:, :, 1]
                q = self.sem_q[sidx](hx)
                slot = (q[..., :4].abs().argmax(-1) * 16384 + (ids & 16383)).clamp(0, 65535)
                v = self.sem_vals(slot).repeat(1, 1, 4)
                streams = streams + 0.1 * self.sem_o[sidx](v).unsqueeze(2)
            streams = layer(streams, cos, sin, mg, ml)
        h = rms_norm(0.6 * streams[:, :, 0] + 0.4 * streams[:, :, 1], self.final_norm)
        targets = ids[:, 1:]
        h_in = h[:, :-1]
        loss = h.new_zeros(())
        tile = 1024
        nt = (h_in.size(1) + tile - 1) // tile
        for s in range(0, h_in.size(1), tile):
            logits = F.linear(h_in[:, s : s + tile], self.emb.weight)
            loss = loss + F.cross_entropy(logits.reshape(-1, VOCAB), targets[:, s : s + tile].reshape(-1))
        return loss / nt + (self.copy_q(h_in) * self.copy_k(h_in)).mean() * 1e-4


def polar5(g: torch.Tensor) -> torch.Tensor:
    rows, cols = g.shape[-2:]
    with torch.autocast(g.device.type, enabled=False):
        x = g.float().reshape(-1, rows, cols)
        x = (x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)).bfloat16()
        if rows > cols:
            x = x.mT
        for i in range(5):
            a, b, c = FAST_QUINTIC
            gram = torch.bmm(x, x.mT)
            if i == 0:
                sq = torch.bmm(gram, gram)
                sc = 0.97 * sq.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12).pow(-0.25)
                s2 = sc.square()
                x = (x.float() * sc).bfloat16()
                corr = (gram.float() * (b * s2) + sq.float() * (c * s2.square())).bfloat16()
            else:
                corr = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.baddbmm(x, corr, x, beta=a)
        return (x.mT if rows > cols else x).reshape_as(g)


class NorMuonCWD(torch.optim.Optimizer):
    def __init__(self, groups):
        super().__init__(groups, dict(lr=0.02, momentum=0.95, beta2=0.95, weight_decay=0.03))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad for p in params]
            bufs, rows_ema = [], []
            for p in params:
                st = self.state[p]
                if not st:
                    st["m"] = torch.zeros_like(p)
                    rshape = (p.size(0), p.size(1), 1) if p.ndim == 3 else (p.size(0), 1)
                    st["v"] = torch.zeros(rshape, device=p.device, dtype=torch.float32)
                bufs.append(st["m"])
                rows_ema.append(st["v"])
            mu, b2, lr, wd = group["momentum"], group["beta2"], group["lr"], group["weight_decay"]
            stacked = params[0].ndim == 3
            torch._foreach_lerp_(bufs, grads, 1.0 - mu)
            batch = torch.cat if stacked else torch.stack
            look = batch(grads).lerp_(batch(bufs), mu)
            u = polar5(look).float()
            parts = u.split(params[0].size(0)) if stacked else u.unbind()
            for p, d_mat, v in zip(params, parts, rows_ema):
                v.lerp_(d_mat.square().mean(dim=-1, keepdim=True), 1.0 - b2)
                d_norm = d_mat * v.clamp_min(1e-8).rsqrt()
                mask = (p.float() * d_norm) > 0
                p.add_((d_norm + wd * torch.where(mask, p.float(), 0.0)).to(p.dtype), alpha=-lr)


def bench(label: str, seq_len: int, micro_b: int, accum: int, swa_w: int):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dev = torch.device("cuda")
    m = SparseV3(swa_3to1=(swa_w > 0)).to(device=dev, dtype=torch.bfloat16)
    by_shape, adam_p = {}, []
    for n, p in m.named_parameters():
        if p.ndim == 3 or (p.ndim == 2 and n.startswith("layers.") and any(k in n for k in (".q.", ".kv.", ".out.", ".up.", ".down."))):
            by_shape.setdefault(tuple(p.shape), []).append(p)
        else:
            adam_p.append(p)
    opt_m = NorMuonCWD([{"params": ps, "lr": 0.02 * (max(1.0, s[-2] / s[-1]) ** 0.5)} for s, ps in by_shape.items()])
    opt_a = torch.optim.AdamW(adam_p, lr=5.6e-4, fused=True)
    cos, sin = precompute_rope(seq_len, dev)
    mg = create_block_mask(lambda b, h, q, k: q >= k, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=dev)
    ml = create_block_mask(lambda b, h, q, k: (q >= k) & ((q - k) < swa_w), B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=dev) if swa_w > 0 else mg
    step_fn = torch.compile(m.forward_loss)
    batches = [torch.randint(0, VOCAB, (micro_b, seq_len), device=dev) for _ in range(accum)]
    toks = micro_b * seq_len * accum

    def one():
        e0, e1, e2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        e0.record()
        opt_m.zero_grad(set_to_none=True)
        opt_a.zero_grad(set_to_none=True)
        for mb in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = step_fn(mb, cos, sin, mg, ml) / accum
            loss.backward()
        e1.record()
        opt_m.step()
        opt_a.step()
        e2.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1), e1.elapsed_time(e2), e0.elapsed_time(e2)

    for _ in range(3):
        one()
    torch.cuda.reset_peak_memory_stats()
    times = [one() for _ in range(8)]
    fb = sum(x[0] for x in times) / 8
    op = sum(x[1] for x in times) / 8
    tot = sum(x[2] for x in times) / 8
    tok_s = toks / (tot / 1000.0)
    proj_B = tok_s * (797.45 / 12.35) * 3600.0 * 0.92 / 1e9
    rec = dict(
        label=label, seq_len=seq_len, micro_b=micro_b, accum=accum, swa_w=swa_w,
        fwd_bwd_ms=round(fb, 1), optim_ms=round(op, 1), total_ms=round(tot, 1),
        tok_s=round(tok_s, 0),
        peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        peak_res_gib=round(torch.cuda.max_memory_reserved() / 1024**3, 2),
        cu_budget=797.45,
        proj_B_797CU=round(proj_B, 2),
    )
    print("TUNE:", json.dumps(rec), flush=True)
    del m, opt_m, opt_a, step_fn, batches, mg, ml
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def main():
    cells = [
        ("4K_SWA1024_B8xA4", 4096, 8, 4, 1024),
        ("4K_SWA1024_B16xA2", 4096, 16, 2, 1024),
        ("4K_SWA512_B16xA2", 4096, 16, 2, 512),
        ("8K_SWA1024_B4xA4", 8192, 4, 4, 1024),
        ("8K_SWA1024_B8xA2", 8192, 8, 2, 1024),
    ]
    out = []
    for args in cells:
        try:
            out.append(bench(*args))
        except Exception as e:
            print("FAIL:", args[0], type(e).__name__, str(e)[:140], flush=True)
    print("TUNE_SUMMARY:", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
