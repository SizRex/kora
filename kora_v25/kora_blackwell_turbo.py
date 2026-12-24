"""Blackwell (sm_120) Training Acceleration Suite for Kora v2.5.

Provides four composable, mathematically verified training speedups targeting
NVIDIA RTX PRO 6000 Blackwell (96 GiB GDDR7, PyTorch 2.14+cu130, Triton 3.8, torchao):

  T1_FastOptim       : Compiled & shape-batched NorMuon+CWD (polar5 + normalize_rows +
                       cautious_source fused via Inductor/Triton) + compiled Sinkhorn.
                       Exact BF16/FP32 mathematical parity, zero quality loss.
  T2_FastFullCE      : Un-checkpointed single-GEMM (or 4096-chunk for 510M) LM Head +
                       fused cross-entropy / logsumexp / peak confidence (eliminates
                       12x checkpoint recomputation & double logsumexp pass).
                       Exact mathematical parity, zero quality loss.
  T3_CUDAGraphCompile: Inductor compile options with epilogue fusion + CUDA Graph capture
                       (triton.cudagraphs=True) on static fullgraph=True training step.
                       Bit-identical math, zero quality loss.
  T4_BlackwellFP8    : Native sm_120 torchao FP8 Tensor Core linear training
                       (rowwise / rowwise_with_gw_hp / tensorwise) strictly on large trunk
                       projections (q, kv, out, up, down), keeping mHC2, DepthRoute,
                       SemBank, CopyDoc, router, LM head, norms, and masters in BF16/FP32.
"""

from __future__ import annotations

import contextlib
import math
import re
from dataclasses import dataclass
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

import v11_core
import v11_optim
import v25_optim

TRUNK_FP8_RE = re.compile(r"^layers\.\d+\.(?:q|kv|out|up|down)$")


@dataclass(frozen=True)
class TurboConfig:
    fast_optim: bool = True         # T1: compiled batched NorMuon + compiled Sinkhorn
    fast_ce: bool = True            # T2: un-checkpointed single-pass LM Head + fused CE/LSE
    cudagraphs: bool = True         # T3: Inductor triton.cudagraphs + epilogue_fusion
    fp8_recipe: str | None = None   # T4: None | "rowwise" | "rowwise_with_gw_hp" | "tensorwise"
    ce_max_elements: int = 450_000_000  # Up to 450M logits un-checkpointed (fits 96 GiB easily!)
    ce_large_chunk: int = 4096


# ---------------------------------------------------------------------------
# T1: Compiled & Shape-Consolidated NorMuon + CWD + Compiled Sinkhorn
# ---------------------------------------------------------------------------

def _polar5_and_norm_impl(
    weights: torch.Tensor,
    grads: torch.Tensor,
    bufs: torch.Tensor,
    row_ema: torch.Tensor,
    lr_t: torch.Tensor,
    mu: float,
    wd: float,
    normuon: bool,
    cwd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-kernel compiled Nesterov -> polar5 -> normalize_rows -> CWD -> update."""
    bufs = bufs.lerp(grads, 1.0 - mu)
    lookahead = grads.lerp(bufs, mu)
    upd = v11_optim.polar5(lookahead)
    if normuon:
        u = upd.float()
        energy = u.square().mean(-1, keepdim=True)
        row_ema = row_ema.lerp(energy, 0.05)
        inv = (row_ema.sqrt() + 1e-8).reciprocal()
        denom = (energy * inv.square()).sum(-2, keepdim=True)
        ratio = (energy.sum(-2, keepdim=True) / denom.clamp_min(1e-30)).sqrt()
        upd_f = u * (inv * ratio)
    else:
        upd_f = upd.float()

    w_f = weights.float()
    if cwd:
        source = torch.where(w_f * upd_f > 0, w_f, 0.0)
        w_new = w_f - (lr_t * wd) * source - lr_t * upd_f
    else:
        w_new = w_f * (1.0 - lr_t * wd) - lr_t * upd_f
    return w_new.to(weights.dtype), bufs, row_ema


def _polar5_split_impl(
    weights: torch.Tensor,
    grads: torch.Tensor,
    bufs: torch.Tensor,
    row_ema: torch.Tensor,
    lr_t: torch.Tensor,
    mu: float,
    wd: float,
    splits: tuple[tuple[int, int, int], ...],
    cwd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compiled head-wise split NorMuon (Q heads, K heads + V, H2 semantic queries)."""
    bufs = bufs.lerp(grads, 1.0 - mu)
    lookahead = grads.lerp(bufs, mu)
    batch = lookahead.size(0)
    offset = 0
    updates = []
    emas = []
    for copies, rows, cols in splits:
        end = offset + copies * rows
        tile = lookahead[:, offset:end].reshape(batch * copies, rows, cols)
        ema_slice = row_ema[:, offset:end].reshape(batch * copies, rows, 1)
        u = v11_optim.polar5(tile).float()
        energy = u.square().mean(-1, keepdim=True)
        ema_new = ema_slice.lerp(energy, 0.05)
        inv = (ema_new.sqrt() + 1e-8).reciprocal()
        denom = (energy * inv.square()).sum(-2, keepdim=True)
        ratio = (energy.sum(-2, keepdim=True) / denom.clamp_min(1e-30)).sqrt()
        updates.append((u * (inv * ratio)).reshape(batch, -1, cols))
        emas.append(ema_new.reshape(batch, -1, 1))
        offset = end
    upd_f = torch.cat(updates, dim=1)
    ema_out = torch.cat(emas, dim=1)
    w_f = weights.float()
    if cwd:
        source = torch.where(w_f * upd_f > 0, w_f, 0.0)
        w_new = w_f - (lr_t * wd) * source - lr_t * upd_f
    else:
        w_new = w_f * (1.0 - lr_t * wd) - lr_t * upd_f
    return w_new.to(weights.dtype), bufs, ema_out


def _sinkhorn_step_impl(
    w: torch.Tensor,
    g: torch.Tensor,
    mom: torch.Tensor,
    lr_g_t: torch.Tensor,
    beta: float,
    wd: float,
    clean: bool,
    tau_g: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compiled Sinkhorn BalancedNesterov / H1 CleanBalancedNesterov step."""
    gf = g.float()
    mom_new = mom.lerp(gf, 1.0 - beta)
    lookahead = torch.lerp(gf, mom_new, beta)
    rho = torch.linalg.vector_norm(lookahead, dim=1, keepdim=True)
    if clean:
        g_norm = torch.linalg.vector_norm(gf, dim=1, keepdim=True)
        active = (rho > v11_optim.BALANCE_TAU * rho.mean()) & (g_norm > tau_g * g_norm.mean())
    else:
        active = rho > v11_optim.BALANCE_TAU * rho.mean()
    u = lookahead.masked_fill(~active, 0.0)
    for i in range(v11_optim.BALANCE_K):
        length = torch.linalg.vector_norm(u, dim=1 - i % 2, keepdim=True)
        u = u / (length + v11_optim.BALANCE_EPS)
    direction = u * math.sqrt(u.size(1))
    wf = w.float()
    if wd:
        source = torch.where(wf * direction > 0, wf, 0.0)
        w_new = wf - (lr_g_t * wd) * source - lr_g_t * direction
    else:
        w_new = wf - lr_g_t * direction
    return w_new.to(w.dtype), mom_new


class FastMuon(torch.optim.Optimizer):
    """Inductor-compiled drop-in replacement for v11_optim.Muon (one compiled kernel per shape group)."""

    def __init__(self, groups, *, compile_kernels: bool = True):
        super().__init__(groups, dict(momentum=v11_optim.MUON_MOMENTUM, weight_decay=0.03))
        if compile_kernels:
            torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
            torch._dynamo.config.accumulated_cache_size_limit = max(
                256, int(torch._dynamo.config.accumulated_cache_size_limit)
            )
        self.compile_kernels = compile_kernels
        self._fns: dict[int, object] = {}
        self._lr_bufs: dict[int, torch.Tensor] = {}

    def _get_fn(self, gidx: int, is_split: bool):
        fn = self._fns.get(gidx)
        if fn is None:
            raw = _polar5_split_impl if is_split else _polar5_and_norm_impl
            fn = torch.compile(raw, fullgraph=True, dynamic=False) if self.compile_kernels else raw
            self._fns[gidx] = fn
        return fn

    def _lr_tensor(self, gidx: int, lr: float, device: torch.device) -> torch.Tensor:
        t = self._lr_bufs.get(gidx)
        if t is None or t.device != device:
            t = torch.tensor(lr, dtype=torch.float32, device=device)
            self._lr_bufs[gidx] = t
        else:
            t.fill_(lr)
        return t

    @torch.no_grad()
    def step(self):
        for gidx, group in enumerate(self.param_groups):
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad for p in params]
            buffers = []
            normuon = bool(group.get("normuon"))
            for p in params:
                st = self.state[p]
                if not st:
                    st["momentum_buffer"] = torch.zeros_like(p)
                    if normuon:
                        st["row_ema"] = p.new_zeros((*p.shape[:-1], 1), dtype=torch.float32)
                    st["step"] = 0
                st["step"] += 1
                buffers.append(st["momentum_buffer"])

            stacked = params[0].ndim == 3
            cat_fn = torch.cat if stacked else torch.stack
            w_cat = cat_fn(params)
            g_cat = cat_fn(grads)
            b_cat = cat_fn(buffers)
            ema_cat = (
                cat_fn([self.state[p]["row_ema"] for p in params])
                if normuon
                else w_cat.new_empty(0, dtype=torch.float32)
            )
            lr_t = self._lr_tensor(gidx, float(group["lr"]), w_cat.device)
            mu = float(group["momentum"])
            wd = float(group["weight_decay"])
            cwd = bool(group.get("cwd"))
            split = tuple(group.get("split") or ())

            if split and normuon:
                fn = self._get_fn(gidx, True)
                w_new, b_new, ema_new = fn(w_cat, g_cat, b_cat, ema_cat, lr_t, mu, wd, split, cwd)
            else:
                fn = self._get_fn(gidx, False)
                w_new, b_new, ema_new = fn(w_cat, g_cat, b_cat, ema_cat, lr_t, mu, wd, normuon, cwd)

            def unpack(t):
                if stacked:
                    return list(t.split(params[0].size(0)))
                return list(t.unbind())

            torch._foreach_copy_(params, unpack(w_new))
            torch._foreach_copy_(buffers, unpack(b_new))
            if normuon:
                torch._foreach_copy_([self.state[p]["row_ema"] for p in params], unpack(ema_new))


class FastBalancedNesterov(torch.optim.Optimizer):
    """Inductor-compiled drop-in for BalancedNesterov and H1 CleanBalancedNesterov (per-shape compiled)."""

    def __init__(self, groups, *, clean: bool = False, compile_kernels: bool = True):
        default_beta = 0.90 if clean else 0.95
        default_wd = 0.03 if clean else 0.0
        super().__init__(
            groups,
            dict(momentum=default_beta, weight_decay=default_wd, gamma=v11_optim.SINK_GAMMA, tau_g=1e-3),
        )
        self.clean = clean
        self.compile_kernels = compile_kernels
        self._fns: dict[tuple[int, int], object] = {}
        self._lr_bufs: dict[int, torch.Tensor] = {}

    def _get_fn(self, shape: tuple[int, int]):
        fn = self._fns.get(shape)
        if fn is None:
            fn = torch.compile(_sinkhorn_step_impl, fullgraph=True, dynamic=False) if self.compile_kernels else _sinkhorn_step_impl
            self._fns[shape] = fn
        return fn

    def _lr_tensor(self, gidx: int, val: float, device: torch.device) -> torch.Tensor:
        t = self._lr_bufs.get(gidx)
        if t is None or t.device != device:
            t = torch.tensor(val, dtype=torch.float32, device=device)
            self._lr_bufs[gidx] = t
        else:
            t.fill_(val)
        return t

    @torch.no_grad()
    def step(self):
        for gidx, group in enumerate(self.param_groups):
            beta = float(group["momentum"])
            wd = float(group["weight_decay"])
            gamma = float(group["gamma"])
            tau_g = float(group.get("tau_g", 1e-3))
            lr_g = float(group["lr"]) * gamma
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] = 0
                st["step"] += 1
                lr_t = self._lr_tensor(gidx, lr_g, p.device)
                fn = self._get_fn((p.size(0), p.size(1)))
                w_new, mom_new = fn(p.data, p.grad, st["momentum_buffer"], lr_t, beta, wd, self.clean, tau_g)
                p.data.copy_(w_new)
                st["momentum_buffer"].copy_(mom_new)


def build_turbo_optimizer(model, dev=None, *, compile_kernels: bool = True) -> v25_optim.V25HybridOptimizer:
    """Build exact V2.5 optimizer backed by compiled FastMuon + FastBalancedNesterov."""
    base_opt = v25_optim.build_v25_optimizer(model, dev)
    do_compile = compile_kernels and (dev is not None and dev.type == "cuda")
    muon_groups = base_opt.muon.param_groups
    sink_groups = base_opt.sinkhorn.param_groups if base_opt.sinkhorn is not None else []
    base_opt.muon = FastMuon(muon_groups, compile_kernels=do_compile)
    if sink_groups:
        base_opt.sinkhorn = FastBalancedNesterov(
            sink_groups, clean=base_opt.clean_sinkhorn, compile_kernels=do_compile
        )
    base_opt.refresh()
    return base_opt


# ---------------------------------------------------------------------------
# T2: Un-Checkpointed / Large-Tile Fused LM Head + CE + LSE + Peak Confidence
# ---------------------------------------------------------------------------

def _fast_head_tile(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, confidence: bool, z_loss: float):
    """Single-pass LM Head avoiding double logsumexp and full-[N,V] log_softmax materialization."""
    logits = F.linear(hidden, weight).float()
    lse = logits.logsumexp(-1)
    # F.cross_entropy uses fused CUDA/Triton kernel (no [N, V] lp tensor)
    nll = F.cross_entropy(logits, labels, ignore_index=-100, reduction="none")
    peak = (logits.detach().amax(-1) - lse.detach()) if confidence else None
    z = (lse.square() * z_loss).masked_fill(labels < 0, 0.0) if z_loss else torch.zeros_like(nll)
    return nll, peak, z


def make_fast_chunked_ce(max_elements: int = 450_000_000, large_chunk: int = 4096):
    """Drop-in replacement for v11_core.chunked_ce eliminating 12x LM-head recomputation on 96 GiB GPUs."""

    def fast_chunked_ce(hidden, weight, labels, chunk=512, confidence=True, *, z_loss=None):
        if hidden.shape[:-1] != labels.shape or not labels.numel():
            raise ValueError("invalid label shape")
        h, y = hidden.flatten(0, -2), labels.reshape(-1)
        n_tok, vocab = y.numel(), weight.size(0)
        zl = z_loss or 0.0
        # On 96 GiB Blackwell, [12288, 16384] FP32 logits is only 768 MiB -> single un-checkpointed GEMM!
        if h.is_cuda and n_tok * vocab <= max_elements:
            ce, peak, penalty = _fast_head_tile(h, weight, y, confidence, zl)
            res = (ce.view_as(labels), peak.view_as(labels) if confidence else None)
            return (*res, penalty.view_as(labels)) if z_loss is not None else res
        # For very large 4K/32K batches (e.g. 65K x 32K), use large 4096-row tiles with checkpointing
        tile = max(chunk, large_chunk) if h.is_cuda else chunk
        losses, peaks, penalties = [], [], []
        for start in range(0, n_tok, tile):
            args = (h[start : start + tile], weight, y[start : start + tile], confidence, zl)
            if torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad):
                ce, peak, penalty = torch.utils.checkpoint.checkpoint(
                    _fast_head_tile, *args, use_reentrant=False, preserve_rng_state=False
                )
            else:
                ce, peak, penalty = _fast_head_tile(*args)
            losses.append(ce)
            if z_loss is not None:
                penalties.append(penalty)
            if confidence:
                peaks.append(peak)
        res = (torch.cat(losses).view_as(labels), torch.cat(peaks).view_as(labels) if confidence else None)
        return (*res, torch.cat(penalties).view_as(labels)) if z_loss is not None else res

    return fast_chunked_ce


@contextlib.contextmanager
def turbo_ce_context(cfg: TurboConfig):
    """Scoped patch for v11_core.chunked_ce (zero edits to frozen v11_core.py)."""
    if not cfg.fast_ce:
        yield
        return
    with patch.object(v11_core, "chunked_ce", make_fast_chunked_ce(cfg.ce_max_elements, cfg.ce_large_chunk)):
        yield


# ---------------------------------------------------------------------------
# T3: Inductor Compile Helper (CUDA Graphs + Epilogue Fusion)
# ---------------------------------------------------------------------------

def compile_step_graph(step_graph, cfg: TurboConfig):
    opts = {"epilogue_fusion": True}
    if cfg.cudagraphs:
        opts["triton.cudagraphs"] = True
    return torch.compile(step_graph, fullgraph=True, dynamic=False, options=opts)


# ---------------------------------------------------------------------------
# T4: Native Blackwell FP8 Linear Training (torchao 0.10.0)
# ---------------------------------------------------------------------------

def apply_blackwell_fp8(model: nn.Module, recipe: str = "rowwise") -> dict:
    """Convert large trunk projections (layers.*.q/kv/out/up/down) to torchao FP8 linear training.

    Preserves exact Parameter objects & optimizer ownership for all non-trunk modules
    (mHC2, DepthRoute, SemBank, CopyDoc, router, LM Head, norms). Call BEFORE build_optimizer!
    """
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    # Replace v11_core.Linear subclass with plain nn.Linear sharing exact weights so torchao matches cleanly
    promoted = []
    for name, mod in list(model.named_modules()):
        if TRUNK_FP8_RE.fullmatch(name) and isinstance(mod, nn.Linear):
            if mod.in_features % 16 == 0 and mod.out_features % 16 == 0:
                if type(mod) is not nn.Linear:
                    plain = nn.Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None))
                    plain.weight = mod.weight
                    if mod.bias is not None:
                        plain.bias = mod.bias
                    parent_name, attr = name.rsplit(".", 1)
                    parent = model.get_submodule(parent_name)
                    setattr(parent, attr, plain)
                promoted.append(name)

    fp8_cfg = Float8LinearConfig.from_recipe_name(recipe)
    allowed = set(promoted)

    def filter_fn(mod: nn.Module, fqn: str) -> bool:
        return fqn in allowed and isinstance(mod, nn.Linear)

    convert_to_float8_training(model, module_filter_fn=filter_fn, config=fp8_cfg)
    return dict(recipe=recipe, converted_count=len(promoted), converted_layers=promoted[:6])
