"""Live G4 Blackwell production-shape speed & VRAM preflight for Kora v3.

Measures exact tok/s, fwd+bwd vs NorMuon+CWD optimizer timing, and peak VRAM
at 131,072 tokens/update across:
  1. Dense 248M @ 4K (Full GQA, Joint MTP)
  2. Dense 248M @ 4K (Full GQA, No MTP)
  3. Sparse 510M-A160M MoE @ 4K (Full GQA, Joint MTP)
  4. Sparse 510M-A160M MoE @ 4K (Full GQA, No MTP)
  5. Sparse 510M-A160M MoE @ 4K (3:1 SWA-1024 + Global, No MTP)
  6. Sparse 510M-A160M MoE @ 8K (3:1 SWA-1024 + Global, No MTP)
"""

from __future__ import annotations

import gc
import json
import math
import time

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
REFINE_QUINTIC = (15.0 / 8.0, -5.0 / 4.0, 3.0 / 8.0)


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    y = F.rms_norm(x, (x.size(-1),), weight, eps)
    return y


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # 50% Partial RoPE: rotate first 32 dims (pairs j, j+16), leave last 32 dims unrotated
    rot, pas = x[..., :32], x[..., 32:]
    a, b = rot[..., :16], rot[..., 16:]
    r = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
    return torch.cat((r, pas), dim=-1)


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
    restored = torch.zeros_like(selected).index_copy(0, order, selected).view(-1, k, x.size(-1))
    return restored, counts, float(ends[-1].item()) / max(1, flat.numel()) - 1.0


class CanonConv(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel_size=4, padding=3, groups=d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x.transpose(1, 2))[..., : x.size(1)]
        return y.transpose(1, 2)


class KoraV3Block(nn.Module):
    def __init__(
        self,
        d: int,
        ff_width: int,
        *,
        is_moe: bool = False,
        experts: int = 24,
        top_k: int = 2,
        expert_width: int = 864,
        is_global: bool = True,
    ):
        super().__init__()
        self.is_moe = is_moe
        self.is_global = is_global
        self.experts = experts
        self.top_k = top_k

        # mHC2 doubly-stochastic stream params (pre/post/res for attn & ffn)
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
            self.router = nn.Linear(d, experts, bias=False)
            self.exp_up = nn.Parameter(torch.empty(experts, expert_width, d))
            self.exp_down = nn.Parameter(torch.empty(experts, d, expert_width))
            nn.init.normal_(self.exp_up, std=0.02)
            nn.init.normal_(self.exp_down, std=0.02)
            self.register_buffer("bias", torch.zeros(experts))

    def _mhc_step(self, streams: torch.Tensor, proj: nn.Linear, fn):
        # streams: [B, T, 2, D]
        mean_x = 0.5 * (streams[:, :, 0] + streams[:, :, 1])
        ctrl = proj(mean_x)
        r_w = torch.sigmoid(ctrl[..., :2])  # read weights
        r_w = r_w / r_w.sum(-1, keepdim=True).clamp_min(1e-6)
        w_w = 2.0 * torch.sigmoid(ctrl[..., 2:4])  # write weights
        p = torch.sigmoid(ctrl[..., 4:5])  # doubly stochastic 2x2 mixer [[p, 1-p], [1-p, p]]
        inp = r_w[..., 0:1] * streams[:, :, 0] + r_w[..., 1:2] * streams[:, :, 1]
        y, aux = fn(inp)
        s0 = p * streams[:, :, 0] + (1.0 - p) * streams[:, :, 1] + w_w[..., 0:1] * y
        s1 = (1.0 - p) * streams[:, :, 0] + p * streams[:, :, 1] + w_w[..., 1:2] * y
        return torch.stack((s0, s1), dim=2), aux

    def forward(self, streams: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask_global, mask_local):
        def attn_fn(x):
            z = self.canon1(rms_norm(x, self.norm1))
            b, t, _ = z.shape
            q = self.q(z).view(b, t, HEADS, HEAD_DIM).transpose(1, 2)
            kv = self.kv(z).view(b, t, 2, KV_HEADS, HEAD_DIM)
            k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
            q = apply_partial_rope(rms_norm(q, self.q_norm), cos, sin)
            k = apply_partial_rope(rms_norm(k, self.k_norm), cos, sin)
            bm = mask_global if self.is_global else mask_local
            y = flex_attention(q, k, v, block_mask=bm, enable_gqa=True)
            gate = torch.sigmoid(self.attn_gate(z)).transpose(1, 2).unsqueeze(-1)
            y = (y * gate).transpose(1, 2).reshape(b, t, D)
            return self.out(y), None

        streams, _ = self._mhc_step(streams, self.mhc_a, attn_fn)

        def ffn_fn(x):
            z = self.canon2(rms_norm(x, self.norm2))
            shared = self.down(F.relu(self.up(z)).square())
            if not self.is_moe:
                return shared, None
            flat = z.reshape(-1, D)
            with torch.autocast(z.device.type, enabled=False):
                logits = F.linear(flat.float(), self.router.weight.float())
                adj = logits.detach() + self.bias
                first = adj.argmax(-1, keepdim=True)
                rem = adj.scatter(-1, first, -torch.inf)
                second = rem.argmax(-1, keepdim=True)
                ids = torch.cat((first, second), -1)
                prob = logits.gather(-1, ids).softmax(-1)
            vals, counts, pad = grouped_relu2_moe(flat, ids, self.exp_up, self.exp_down)
            routed = (self.top_k * (prob.unsqueeze(-1) * vals.float()).sum(1)).to(shared.dtype).view_as(shared)
            return shared + routed, (counts, pad)

        streams, aux = self._mhc_step(streams, self.mhc_f, ffn_fn)
        return streams, aux


class KoraV3PreflightModel(nn.Module):
    def __init__(
        self,
        *,
        sparse: bool,
        joint_mtp: bool,
        swa_3to1: bool,
    ):
        super().__init__()
        self.sparse = sparse
        self.joint_mtp = joint_mtp
        self.swa_3to1 = swa_3to1
        self.emb = nn.Embedding(VOCAB, D)
        # Static Engram tables (exact Kora v3 footprint: 262,144x64 + 131,072x64)
        self.engram1 = nn.Embedding(262144, 64)
        self.engram2 = nn.Embedding(131072, 64)
        self.engram_p1 = nn.Linear(64, D, bias=False)
        self.engram_p2 = nn.Linear(64, D, bias=False)

        # Shared Semantic Bank (4 x 128 x 128 = 65,536 values x 128 -> factored proxy)
        self.sem_vals = nn.Embedding(4 * 128 * 128, 128)
        self.sem_q = nn.ModuleList([nn.Linear(D, 256, bias=False) for _ in range(3)])
        self.sem_o = nn.ModuleList([nn.Linear(512, D, bias=False) for _ in range(3)])

        n_layers = 14 if sparse else 22
        self.engram_sites = {1: 0, 10: 1} if sparse else {2: 0, 16: 1}
        self.sem_sites = {3: 0, 7: 1, 10: 2} if sparse else {5: 0, 11: 1, 16: 2}
        layers = []
        for i in range(n_layers):
            is_global = (not swa_3to1) or ((i + 1) % 4 == 0) or (i == n_layers - 1)
            if sparse:
                if i < 2:
                    layers.append(KoraV3Block(D, 3168, is_moe=False, is_global=is_global))
                else:
                    layers.append(
                        KoraV3Block(D, 1440, is_moe=True, experts=24, top_k=2, expert_width=864, is_global=is_global)
                    )
            else:
                layers.append(KoraV3Block(D, 4224, is_moe=False, is_global=is_global))
        self.layers = nn.ModuleList(layers)
        self.final_norm = nn.Parameter(torch.ones(D))

        # CopyDoc pointer (tiled 64-dim projection)
        self.copy_q = nn.Linear(D, 64, bias=False)
        self.copy_k = nn.Linear(D, 64, bias=False)

        if joint_mtp:
            self.mtp_proj = nn.Linear(2 * D, D, bias=False)
            self.mtp_block = KoraV3Block(D, 2048, is_moe=False, is_global=True)

    def forward_loss(self, ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask_global, mask_local):
        b, t = ids.shape
        x = self.emb(ids)
        streams = torch.stack((x, x), dim=2)
        h_hash1 = (ids * 2654435761) & 262143
        h_hash2 = (ids * 2246822519) & 131071

        for i, layer in enumerate(self.layers):
            if i in self.engram_sites:
                idx = self.engram_sites[i]
                eg = self.engram_p1(self.engram1(h_hash1)) if idx == 0 else self.engram_p2(self.engram2(h_hash2))
                streams = streams + 0.1 * eg.unsqueeze(2)
            if i in self.sem_sites:
                sidx = self.sem_sites[i]
                hx = 0.6 * streams[:, :, 0] + 0.4 * streams[:, :, 1]
                q = self.sem_q[sidx](hx)
                # Compact 4-head lookup proxy matching v3 memory bandwidth
                slot = (q[..., :4].abs().argmax(-1) * 16384 + (ids & 16383)).clamp(0, 65535)
                v = self.sem_vals(slot).repeat(1, 1, 4)
                streams = streams + 0.1 * self.sem_o[sidx](v).unsqueeze(2)
            streams, _ = layer(streams, cos, sin, mask_global, mask_local)

        h = rms_norm(0.6 * streams[:, :, 0] + 0.4 * streams[:, :, 1], self.final_norm)
        # Tiled CE loss (chunk=1024) matching production trainer
        targets = ids[:, 1:]
        h_in = h[:, :-1]
        loss_main = h.new_zeros(())
        tile = 1024
        n_tiles = (h_in.size(1) + tile - 1) // tile
        for s in range(0, h_in.size(1), tile):
            logits = F.linear(h_in[:, s : s + tile], self.emb.weight)
            loss_main = loss_main + F.cross_entropy(logits.reshape(-1, VOCAB), targets[:, s : s + tile].reshape(-1))
        loss_main = loss_main / n_tiles

        # Lightweight tiled CopyDoc auxiliary pointer cost (1024 query tiles)
        cq = self.copy_q(h_in)
        ck = self.copy_k(h_in)
        loss_copy = (cq * ck).mean() * 1e-4

        loss_mtp = h.new_zeros(())
        if self.joint_mtp:
            next_emb = self.emb(ids[:, 1:-1])
            d_in = self.mtp_proj(torch.cat((h[:, :-2], next_emb), dim=-1))
            d_streams = torch.stack((d_in, d_in), dim=2)
            # Slice RoPE/mask to T-2 for MTP block
            d_streams, _ = self.mtp_block(
                d_streams,
                cos[:, :, : t - 2],
                sin[:, :, : t - 2],
                mask_global,
                mask_global,
            )
            dh = rms_norm(0.6 * d_streams[:, :, 0] + 0.4 * d_streams[:, :, 1], self.final_norm)
            t2 = ids[:, 2:]
            nt2 = (dh.size(1) + tile - 1) // tile
            for s in range(0, dh.size(1), tile):
                logits2 = F.linear(dh[:, s : s + tile], self.emb.weight)
                loss_mtp = loss_mtp + F.cross_entropy(logits2.reshape(-1, VOCAB), t2[:, s : s + tile].reshape(-1))
            loss_mtp = 0.30 * (loss_mtp / nt2)

        return loss_main + loss_mtp + loss_copy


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
    """Shape-batched NorMuon + Cautious Weight Decay supporting 2D and 3D [E,R,C] expert weights."""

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
                row_ms = d_mat.square().mean(dim=-1, keepdim=True)
                v.lerp_(row_ms, 1.0 - b2)
                d_norm = d_mat * v.clamp_min(1e-8).rsqrt()
                # Cautious weight decay: only decay where sign(param) == sign(update)
                mask = (p.float() * d_norm) > 0
                p.add_((d_norm + wd * torch.where(mask, p.float(), 0.0)).to(p.dtype), alpha=-lr)


def make_optimizers(model: nn.Module):
    by_shape: dict[tuple[int, ...], list[nn.Parameter]] = {}
    adam_params = []
    for name, p in model.named_parameters():
        if p.ndim == 3 or (p.ndim == 2 and name.startswith("layers.") and any(k in name for k in (".q.", ".kv.", ".out.", ".up.", ".down."))):
            by_shape.setdefault(tuple(p.shape), []).append(p)
        else:
            adam_params.append(p)
    muon_groups = [{"params": ps, "lr": 0.02 * math.sqrt(max(1.0, shape[-2] / shape[-1]))} for shape, ps in by_shape.items()]
    return NorMuonCWD(muon_groups), torch.optim.AdamW(adam_params, lr=5.6e-4, fused=True)


def run_cell(label: str, *, sparse: bool, joint_mtp: bool, swa_3to1: bool, seq_len: int, micro_b: int, accum: int):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")

    model = KoraV3PreflightModel(sparse=sparse, joint_mtp=joint_mtp, swa_3to1=swa_3to1).to(device=device, dtype=torch.bfloat16)
    total_params = sum(p.numel() for p in model.parameters())
    exp_params = sum(p.numel() for n, p in model.named_parameters() if "exp_" in n)
    active_params = total_params - (exp_params * 22 // 24) if sparse else total_params

    opt_m, opt_a = make_optimizers(model)
    cos, sin = precompute_rope(seq_len, device)

    def causal_mask(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    def swa_mask(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & ((q_idx - kv_idx) < 1024)

    mask_global = create_block_mask(causal_mask, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)
    mask_local = create_block_mask(swa_mask, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device) if swa_3to1 else mask_global

    # When joint_mtp is enabled, MTP block runs on length seq_len-2; keep a matching mask
    mask_mtp = create_block_mask(causal_mask, B=None, H=None, Q_LEN=seq_len - 2, KV_LEN=seq_len - 2, device=device) if joint_mtp else None
    if joint_mtp:
        orig_forward = model.forward_loss

        def wrapped_forward(ids, c, s, mg, ml):
            b, t = ids.shape
            x = model.emb(ids)
            streams = torch.stack((x, x), dim=2)
            h_hash1 = (ids * 2654435761) & 262143
            h_hash2 = (ids * 2246822519) & 131071
            for i, layer in enumerate(model.layers):
                if i in model.engram_sites:
                    idx = model.engram_sites[i]
                    eg = model.engram_p1(model.engram1(h_hash1)) if idx == 0 else model.engram_p2(model.engram2(h_hash2))
                    streams = streams + 0.1 * eg.unsqueeze(2)
                if i in model.sem_sites:
                    sidx = model.sem_sites[i]
                    hx = 0.6 * streams[:, :, 0] + 0.4 * streams[:, :, 1]
                    q = model.sem_q[sidx](hx)
                    slot = (q[..., :4].abs().argmax(-1) * 16384 + (ids & 16383)).clamp(0, 65535)
                    v = model.sem_vals(slot).repeat(1, 1, 4)
                    streams = streams + 0.1 * model.sem_o[sidx](v).unsqueeze(2)
                streams, _ = layer(streams, c, s, mg, ml)
            h = rms_norm(0.6 * streams[:, :, 0] + 0.4 * streams[:, :, 1], model.final_norm)
            targets = ids[:, 1:]
            h_in = h[:, :-1]
            loss_main = h.new_zeros(())
            tile = 1024
            nt = (h_in.size(1) + tile - 1) // tile
            for st in range(0, h_in.size(1), tile):
                logits = F.linear(h_in[:, st : st + tile], model.emb.weight)
                loss_main = loss_main + F.cross_entropy(logits.reshape(-1, VOCAB), targets[:, st : st + tile].reshape(-1))
            loss_main = loss_main / nt
            loss_copy = (model.copy_q(h_in) * model.copy_k(h_in)).mean() * 1e-4
            next_emb = model.emb(ids[:, 1:-1])
            d_in = model.mtp_proj(torch.cat((h[:, :-2], next_emb), dim=-1))
            d_streams = torch.stack((d_in, d_in), dim=2)
            d_streams, _ = model.mtp_block(d_streams, c[:, :, : t - 2], s[:, :, : t - 2], mask_mtp, mask_mtp)
            dh = rms_norm(0.6 * d_streams[:, :, 0] + 0.4 * d_streams[:, :, 1], model.final_norm)
            t2 = ids[:, 2:]
            nt2 = (dh.size(1) + tile - 1) // tile
            loss_mtp = h.new_zeros(())
            for st in range(0, dh.size(1), tile):
                logits2 = F.linear(dh[:, st : st + tile], model.emb.weight)
                loss_mtp = loss_mtp + F.cross_entropy(logits2.reshape(-1, VOCAB), t2[:, st : st + tile].reshape(-1))
            return loss_main + 0.30 * (loss_mtp / nt2) + loss_copy

        step_fn = torch.compile(wrapped_forward)
    else:
        step_fn = torch.compile(model.forward_loss)

    toks_per_step = micro_b * seq_len * accum
    batches = [torch.randint(0, VOCAB, (micro_b, seq_len), device=device) for _ in range(accum)]

    def one_update():
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e0.record()
        opt_m.zero_grad(set_to_none=True)
        opt_a.zero_grad(set_to_none=True)
        for mb in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = step_fn(mb, cos, sin, mask_global, mask_local) / accum
            loss.backward()
        e1.record()
        opt_m.step()
        opt_a.step()
        e2.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1), e1.elapsed_time(e2), e0.elapsed_time(e2)

    t_compile0 = time.perf_counter()
    for _ in range(3):
        one_update()
    compile_s = time.perf_counter() - t_compile0

    torch.cuda.reset_peak_memory_stats()
    fb_ms, op_ms, tot_ms = [], [], []
    for _ in range(8):
        fb, op, tot = one_update()
        fb_ms.append(fb)
        op_ms.append(op)
        tot_ms.append(tot)

    mean_fb = sum(fb_ms) / len(fb_ms)
    mean_op = sum(op_ms) / len(op_ms)
    mean_tot = sum(tot_ms) / len(tot_ms)
    tok_s = toks_per_step / (mean_tot / 1000.0)
    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
    peak_res = torch.cuda.max_memory_reserved() / 1024**3
    cu_budget = 827.45 if joint_mtp else 797.45
    hours = cu_budget / 12.35
    proj_B = (tok_s * hours * 3600.0 * 0.92) / 1e9

    rec = dict(
        label=label,
        total_M=round(total_params / 1e6, 2),
        active_M=round(active_params / 1e6, 2),
        seq_len=seq_len,
        micro_b=micro_b,
        accum=accum,
        toks_per_step=toks_per_step,
        compile_3steps_s=round(compile_s, 1),
        fwd_bwd_ms=round(mean_fb, 1),
        optim_ms=round(mean_op, 1),
        total_ms=round(mean_tot, 1),
        optim_pct=round(100.0 * mean_op / mean_tot, 1),
        tok_s=round(tok_s, 0),
        peak_alloc_gib=round(peak_alloc, 2),
        peak_res_gib=round(peak_res, 2),
        proj_B_tokens_in_budget=round(proj_B, 2),
        cu_budget=cu_budget,
    )
    print("RESULT:", json.dumps(rec), flush=True)
    del model, opt_m, opt_a, step_fn, batches, mask_global, mask_local, mask_mtp
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def main():
    print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, flush=True)
    cells = [
        ("Dense_248M_4K_JointMTP", dict(sparse=False, joint_mtp=True, swa_3to1=False, seq_len=4096, micro_b=4, accum=8)),
        ("Dense_248M_4K_NoMTP", dict(sparse=False, joint_mtp=False, swa_3to1=False, seq_len=4096, micro_b=4, accum=8)),
        ("Sparse_510M_A160M_4K_JointMTP", dict(sparse=True, joint_mtp=True, swa_3to1=False, seq_len=4096, micro_b=4, accum=8)),
        ("Sparse_510M_A160M_4K_NoMTP", dict(sparse=True, joint_mtp=False, swa_3to1=False, seq_len=4096, micro_b=4, accum=8)),
        ("Sparse_510M_A160M_4K_SWA1024_NoMTP", dict(sparse=True, joint_mtp=False, swa_3to1=True, seq_len=4096, micro_b=4, accum=8)),
        ("Sparse_510M_A160M_8K_SWA1024_NoMTP", dict(sparse=True, joint_mtp=False, swa_3to1=True, seq_len=8192, micro_b=2, accum=8)),
    ]
    out = []
    for label, kw in cells:
        try:
            out.append(run_cell(label, **kw))
        except torch.cuda.OutOfMemoryError:
            print(f"OOM on {label}, retrying with micro_b//2 & accum*2...", flush=True)
            kw2 = dict(kw, micro_b=max(1, kw["micro_b"] // 2), accum=kw["accum"] * 2)
            out.append(run_cell(label, **kw2))
    print("SUMMARY_JSON:", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
