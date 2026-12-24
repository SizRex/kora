"""Paired Kora Blackwell pass-2 benchmark. Run only on an idle sm_120 GPU.

Use --dry-run for the CPU/meta census. The default run prints all records to
stdout. No files, training checkpoints, cloud clients or external data needed.

Production is an explicit shape fixture. Twelve routed layers need 350,355,456
inactive weights to reach the 510M/A160M budget. With 24 experts, top-2 and
width 576 that means three matrices per expert (SwiGLU with packed gate/up).
Two ReLU^2 matrices at 576 would yield only 233,570,304 inactive weights.
The optional relu2-864 profile preserves the three-matrix parameter budget.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import gc
import json
import math
import statistics
import time
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

import blackwell_triton_ops as ops
import kora_blackwell_turbo as turbo
import v11_core
import v11_dispatch
import v11_frontier
import v11_models
import v11_optim
import v11_semantic
import v25_arms
import v25_optim
import v25_pilot

SEED = 4829
GIB = 1024 ** 3
VRAM_LIMIT = 90.0


@dataclass(frozen=True)
class ProductionConfig(v11_models.Config):
    vocab: int = 32768
    context: int = 4096
    layers: int = 14
    d: int = 768
    heads: int = 12
    kv: int = 4
    ff: int = 3168
    shared: int = 1440
    experts: int = 24
    top_k: int = 2
    expert_width: int = 576
    gated_experts: bool = True
    theta: int = 500000
    bi: int = 262144
    tri: int = 262144
    sem_side: int = 128
    sem_value: int = 128
    readers: tuple = (3, 7, 10)
    mtp_weight: float = 0.0
    checkpoint_blocks: bool = True

    def __post_init__(self):
        # The frozen Config intentionally accepts only 12 layers and V=16384.
        if self.d != self.heads * 64 or self.heads % self.kv or self.layers != 14:
            raise ValueError("invalid production GQA")
        if self.vocab != 32768 or self.context != 4096 or self.top_k != 2 or self.experts != 24:
            raise ValueError("invalid production shape")
        if self.expert_width * (3 if self.gated_experts else 2) != 1728:
            raise ValueError("invalid routed parameter budget")


class _ProductionBlock(v11_frontier.FrontierBlock):
    def forward(self, x, rope, allowed, cache, i, value0, route, rel, *, trial=False):
        fn = super().forward
        args = x, rope, allowed, cache, i, value0, route, rel
        if self.c.checkpoint_blocks and self.training and torch.is_grad_enabled():
            # Dropout draws are external. The block itself has no randomness.
            return checkpoint(fn, *args, trial=trial, use_reentrant=False, preserve_rng_state=False)
        return fn(*args, trial=trial)


class ProductionModel(v11_models.Model):
    """Reuse the actual V11 feature, objective, CopyDoc and commit implementations."""

    def __init__(self, c):
        nn.Module.__init__(self)
        self.name = self.arena_name = "Global_4K_510M_A160M"
        self.c, self.k, self.streams = c, 0, 2
        self.v25_flags = frozenset()
        self.use_muon = self.balanced = self.normuon = self.cwd = self.partial = True
        self.use_shared = self.canon = self.mhc = self.gated = self.relu2 = True
        self.sites = tuple(range(2, c.layers))
        self.local_layers, self.window, self.pack_documents = (), None, None
        self.moe_experts, self.moe_top_k, self.routed_width = c.experts, c.top_k, c.expert_width
        self.sem_mode, self.anchor, self.fast, self.mtp = "xor", c.base_anchor, None, None
        self.emb = nn.Embedding(c.vocab + 1, c.d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList()
        for i in range(c.layers):
            routed = i in self.sites
            layer = _ProductionBlock(c, c.ff, c.shared if routed else c.ff, partial=True)
            if routed:
                std = 0.02 / math.sqrt(2 * c.layers)
                experts = v25_arms.V25RoutedExperts(
                    c.d, c.expert_width, std, experts=c.experts, top_k=c.top_k
                )
                if c.gated_experts:
                    experts.up = nn.Parameter(torch.empty(c.experts, 2 * c.expert_width, c.d))
                    nn.init.uniform_(experts.up, -1.0 / math.sqrt(c.d), 1.0 / math.sqrt(c.d))
                experts.path = "tiled"
                layer.experts = experts
            self.layers.append(layer)
        self.final = v11_core.norm(c.d)
        self.memory = v11_core.Static(c)
        for table in self.memory.tables:
            nn.init.normal_(table.weight, std=0.02)
        self.bank = v11_semantic.SharedSemBank(c, self.sem_mode)
        self.semantic = nn.ModuleDict({str(i): v11_semantic.Semantic(c, self.sem_mode) for i in c.readers})
        self.depth = nn.ModuleDict({str(i): v11_core.DepthRoute(c) for i in range(1, c.layers)})
        self.pointer = v11_core.CopyDoc(c)
        phase = torch.arange(c.context, dtype=torch.float32)[:, None] * c.theta ** (
            -torch.arange(0, c.head, 2, dtype=torch.float32) / c.head
        )
        self.register_buffer("rope", torch.stack((phase.cos(), phase.sin())), persistent=False)
        self.cache_dtype = torch.float32


@contextlib.contextmanager
def production_context(c):
    """Keep the wider vocabulary and gated expert adapter local to this run."""
    with (patch.object(v11_core, "V", c.vocab), patch.object(v11_core, "BOS", c.vocab),
          patch.object(v11_core, "MISSING", c.vocab + 1), patch.object(v11_models, "V", c.vocab),
          patch.object(v11_models, "BOS", c.vocab),
          patch.object(v11_dispatch, "grouped_rows", ops._packed_rows),
          patch.object(v11_dispatch, "tiled_rows", ops._safe_tiled)):
        yield


@dataclass(frozen=True)
class Mode:
    name: str
    turbo: bool = False
    consolidated: bool = False
    graph: bool = False
    fused: bool = False
    recipe: str | None = None
    fp8_moe: bool = False


ARENA = (
    Mode("BF16"),
    Mode("T1+T2", True),
    Mode("+ConsolidatedMuon", True, True),
    Mode("+CUDAGraphFix", True, True, True),
    Mode("+TritonMHC/Canon", True, True, True, True),
    Mode("+FP8_tensor", True, True, True, True, "tensorwise"),
    Mode("+FP8_rowwise", True, True, True, True, "rowwise"),
)
PRODUCTION = (
    Mode("BF16"),
    Mode("Pass2_BF16", True, True, True, True),
    Mode("Pass2_FP8_trunk", True, True, True, True, "rowwise"),
    Mode("Pass2_FP8_trunk+FP8_MoE", True, True, True, True, "rowwise", True),
)


def build_model(config=None):
    if config is None:
        return v25_arms.build_v25_model("F0_KoraV2_Freeze", seed=SEED)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        return ProductionModel(config)


def census(config=None):
    """Build the real module tree without allocating its parameter storage."""
    with torch.device("meta"):
        model = build_model(config)
        info = v25_arms.v25_census(model)
        _, groups = v25_optim._partition_v25(model, h2=False)
        c = model.c
        info.update(layers=len(model.layers), d=c.d, heads=c.heads, kv=c.kv, head_dim=c.head,
                    batch=16 if config else 12, context=c.context, vocab=c.vocab,
                    global_layers=c.layers - len(model.local_layers), width=model.routed_width,
                    sites=len(model.sites), gated_experts=bool(config and c.gated_experts),
                    ffn_widths=sorted({b.up.out_features for b in model.layers}),
                    engram_rows=[table.num_embeddings for table in model.memory.tables],
                    muon_batches=len(ops._plan(groups)))
        if config is not None:
            if not (509_000_000 <= info["stored_params"] <= 511_000_000
                    and 159_000_000 <= info["active_params"] <= 161_000_000
                    and info["inactive_params"] == 350_355_456):
                raise ValueError(f"production census mismatch: {info}")
        elif (info["stored_params"], info["active_params"]) != (103_823_888, 56_637_968):
            raise ValueError("arena census mismatch")
        return info


def make_inputs(c, batch, steps, device):
    """Same synthetic labels and explicit dropout draws in every mode."""
    gen = torch.Generator(device=device).manual_seed(SEED)
    dropout = torch.Generator(device=device).manual_seed(SEED + 99)
    batches = []
    for _ in range(steps):
        x = torch.randint(c.vocab, (batch, c.context), device=device, generator=gen)
        y = torch.randint(c.vocab, x.shape, device=device, generator=gen)
        x[:, 0] = c.vocab
        if c.context == 1024:
            # Match the two packed arena documents. Mask predictions across
            # both boundaries so the 12 * 1022 denominator is actually true.
            x[:, 512] = c.vocab
            y[:, 511] = -100
            y[:, -1] = -100
        # The production profile is one global document per 4096-token row.
        draws = (torch.rand(batch, 1, 1, device=device, generator=dropout),
                 torch.rand(x.shape, device=device, generator=dropout))
        batches.append((x, y, draws))
    counts = torch.stack([((y >= 0) & (y != c.vocab)).sum() for _, y, _ in batches]).tolist()
    if min(counts) <= 0 or len(set(counts)) != 1:
        raise ValueError("unexpected supervised token count")
    return batches, int(counts[0])


def _graph_stats(device):
    # A compile flag alone is insufficient evidence that Inductor recorded.
    try:
        from torch._dynamo.utils import counters
        from torch._inductor.cudagraph_trees import get_manager
        manager = get_manager(device.index, create_if_none_exists=False)
        nodes = 0 if manager is None else sum(1 + r.num_descendants() for r in manager.get_roots())
        return nodes, int(counters["inductor"]["cudagraph_skips"])
    except (ImportError, AttributeError, TypeError):
        return None, None


def _check_fused(device, dim):
    """Independent BF16 kernel check before timing any fused training run."""
    g = torch.Generator(device=device).manual_seed(8503)
    hc = v11_frontier.HyperConnection(dim).to(device)
    conv = v11_frontier.CanonConv(dim).to(device)
    with torch.no_grad():
        conv.weight.copy_(torch.randn(4, dim, device=device, generator=g) * 0.3)
    x = torch.randn(2, 67, 2, dim, device=device, generator=g, requires_grad=True)
    rel = (torch.arange(67, device=device)[None, :] % 11).expand(2, -1).contiguous()
    delta = torch.randn(2, 67, dim, device=device, generator=g,
                        dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(x.shape, device=device, generator=g)
    params = x, hc.proj.weight, conv.weight, delta

    def product(x, delta, rel):
        read, control = hc(x)
        return hc.write(x, control, conv(read, rel) + delta)

    def evaluate(fn):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            y = fn(x, delta, rel)
        return y.detach(), *torch.autograd.grad(y, params, dy)

    ref = evaluate(product)
    with ops.fused_frontier_context():
        got = evaluate(torch.compile(product, fullgraph=True, dynamic=False))
    errors = []
    for a, b in zip(got, ref, strict=True):
        err = float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1.0e-12))
        if not math.isfinite(err) or err > 0.02:
            raise ValueError(f"mHC/Canon CUDA qualification failed, relative L2={err}")
        errors.append(err)
    print(f"  mHC/Canon BF16 preflight max relative L2={max(errors):.6g}", flush=True)


def _optimizer(model, device, mode, triton_sinkhorn):
    if mode.consolidated:
        return ops.build_pass2_optimizer(model, device, triton_sinkhorn=triton_sinkhorn)
    if mode.turbo:
        return turbo.build_turbo_optimizer(model, device, compile_kernels=True)
    return v25_optim.build_v25_optimizer(model, device)


def _gradient_sample(model):
    """Same post-clip coordinates for paired production runs, outside the timer."""
    samples = []
    for layer in (model.layers[0], model.layers[len(model.layers) // 2], model.layers[-1]):
        params = [layer.q.weight, layer.kv.weight, layer.out.weight, layer.up.weight, layer.down.weight]
        if layer.experts is not None:
            params.extend((layer.experts.up, layer.experts.down, layer.experts.router.weight))
        for p in params:
            if p.grad is None:
                raise RuntimeError("missing production gradient")
            flat = p.grad.detach().flatten()
            samples.append(flat[::max(1, flat.numel() // 256)][:256])
    sample = torch.cat(samples).float().cpu()
    if not bool(torch.isfinite(sample).all()) or not bool(sample.norm() > 0):
        raise FloatingPointError("invalid production gradient sample")
    return sample


def _measure(mode, config, device, qual, native, steps, warmup, triton_sinkhorn):
    batch = 16 if config else 12
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model(config).to(device).train()
    fp8 = ops.apply_blackwell_fp8_v2(model, mode.recipe) if mode.recipe else None
    if fp8 and (not fp8["active_cuda"] or fp8["converted_count"] != 5 * model.c.layers):
        raise RuntimeError(f"incomplete trunk conversion: {fp8}")
    if (native.path != "native_bf16" or native.device != device or native.shape != qual.shape
            or len(native.cases) != 3 or not native.compiled):
        raise RuntimeError("missing independent native BF16 preflight")
    model.configure_dispatch("grouped", verified=dict(
        native=True, device=native.device.type, width=native.shape[-1], cases=native.cases,
    ))
    attention = v11_core.configure_attention(model, "flex", batch=batch)
    if attention["attn"] != "flex":
        raise RuntimeError(f"FlexAttention preflight failed: {attention['fallback']}")
    batches, valid = make_inputs(model.c, batch, steps, device)
    opt = _optimizer(model, device, mode, triton_sinkhorn)
    cfg = turbo.TurboConfig(fast_optim=mode.turbo, fast_ce=mode.turbo, cudagraphs=mode.graph)
    guard = (ops.cuda_graph_safe_context(model, qualification=qual) if mode.graph
             else contextlib.nullcontext(ops.GraphInputs(model)))
    times, opt_times, losses, norms, samples = [], [], [], [], []
    with (guard as inputs, ops.fused_frontier_context(mode.fused), turbo.turbo_ce_context(cfg)):
        step = torch.compile(v25_pilot.training_graph_v25(model), fullgraph=True, dynamic=False,
                             options={"triton.cudagraphs": mode.graph, "epilogue_fusion": True})
        before = _graph_stats(device) if mode.graph else (None, None)
        for i, (x, y, draws) in enumerate(batches):
            if mode.graph:
                torch.compiler.cudagraph_mark_step_begin()
            args = inputs.prepare(x, y, draws)
            opt.zero_grad(set_to_none=True)
            frac = v25_pilot.schedule_factor_v25(i + 1, 1372)
            for group in opt.param_groups:
                group["lr"] = frac * v11_optim.ADAM_PEAK * group["mult"]
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, slots, stats, routes = step(*args)
            meter = []
            grad = v25_pilot.update_v25(model, opt, loss, slots, y, device, routes, meter=meter)
            torch.cuda.synchronize(device)
            elapsed = (time.perf_counter() - t0) * 1000.0
            lv, gn = float(loss.detach()), float(grad)
            if not (math.isfinite(lv) and math.isfinite(gn) and gn > 0 and len(meter) == 2):
                raise FloatingPointError(f"invalid update at step {i + 1}: loss={lv}, norm={gn}")
            losses.append(lv)
            norms.append(gn)
            if config:
                samples.append(_gradient_sample(model))
            if i >= warmup:
                times.append(elapsed)
                opt_times.append(meter[0].elapsed_time(meter[1]))
            if i in (0, warmup - 1, steps - 1):
                print(f"  {mode.name} step {i+1}/{steps} L={lv:.7f} grad={gn:.7f}", flush=True)
            # Do not keep CUDA graph outputs live across iterations.
            del loss, slots, stats, routes, grad, args, meter
        after = _graph_stats(device) if mode.graph else (None, None)
    med_ms = statistics.median(times)
    alloc, reserved = (v(device) / GIB for v in (torch.cuda.max_memory_allocated,
                                                 torch.cuda.max_memory_reserved))
    graphs = skipped = None
    if mode.graph and before[0] is not None and after[0] is not None:
        graphs, skipped = after[0] - before[0], after[1] - before[1]
    return dict(name=mode.name, dispatch=qual.path, fallback=qual.reason, fp8=fp8,
                steps=steps, warmup=warmup, valid_tokens=valid,
                ms_step=med_ms, opt_ms=statistics.median(opt_times), tok_s=1000.0 * valid / med_ms,
                aggregate_tok_s=1000.0 * valid * len(times) / sum(times),
                allocated_gib=alloc, reserved_gib=reserved, within_vram=reserved <= VRAM_LIMIT,
                losses=losses, grad_norms=norms, graph_nodes=graphs, graph_skips=skipped,
                _samples=samples, moe_fp8_requested=mode.fp8_moe,
                capture_verified=not mode.graph or (graphs is not None and graphs > 0 and skipped == 0),
                moe_fp8_active=qual.path in ("native_fp8", "triton_fp8"),
                triton_sinkhorn=bool(mode.consolidated and opt.sinkhorn.use_triton))


def compare(rec, ref, fp8):
    """Report observed differences over every step, including warmup."""
    dl = [abs(a - b) for a, b in zip(rec["losses"], ref["losses"], strict=True)]
    dg = [abs(a - b) / max(abs(b), 1.0e-12)
          for a, b in zip(rec["grad_norms"], ref["grad_norms"], strict=True)]
    if rec["_samples"]:
        actual = torch.stack(rec["_samples"]).double()
        expected = torch.stack(ref["_samples"]).double()
        cos = torch.nn.functional.cosine_similarity(actual, expected, dim=-1)
        rel = (actual - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1.0e-12)
        rec.update(grad_sample_elements=actual.size(-1), grad_cosines=cos.tolist(),
                   grad_sample_rel_l2=rel.tolist(), min_grad_cosine=float(cos.min()))
    # Diagnostics for this synthetic trajectory, not a training quality claim.
    loss_atol, grad_rtol = (0.25, 0.40) if fp8 else (0.05, 0.15)
    rec.update(speedup=rec["tok_s"] / ref["tok_s"], max_loss_abs=max(dl),
               max_grad_norm_rel=max(dg), delta_l1=dl[0], delta_last=dl[-1],
               loss_atol=loss_atol, grad_norm_rtol=grad_rtol,
               parity_ok=max(dl) <= loss_atol and max(dg) <= grad_rtol)


def _print_result(rec, target):
    status = "PASS" if rec["parity_ok"] and rec["within_vram"] and rec["capture_verified"] else "CHECK"
    if status == "PASS" and rec["moe_fp8_requested"] and not rec["moe_fp8_active"]:
        status = "FALLBACK"
    print(f"[{rec['name']}] {status} {rec['tok_s']:,.1f} tok/s ({rec['speedup']:.3f}x) | "
          f"{rec['ms_step']:.3f} ms/step | opt_ms={rec['opt_ms']:.3f} | "
          f"VRAM allocated/reserved={rec['allocated_gib']:.2f}/{rec['reserved_gib']:.2f} GiB | "
          f"L1={rec['losses'][0]:.7f} L{rec['steps']}={rec['losses'][-1]:.7f} | "
          f"max abs dL={rec['max_loss_abs']:.6g} max rel dGradNorm={rec['max_grad_norm_rel']:.4%} | "
          f"MoE={rec['dispatch']} graph_nodes={rec['graph_nodes']} skips={rec['graph_skips']} | "
          f"target {target:,} {'met' if rec['tok_s'] >= target else 'below'}", flush=True)
    if "grad_cosines" in rec:
        print(f"  paired gradient coordinates={rec['grad_sample_elements']} "
              f"cosine first/min={rec['grad_cosines'][0]:.6f}/{rec['min_grad_cosine']:.6f} "
              f"max relative L2={max(rec['grad_sample_rel_l2']):.6g}", flush=True)
    if rec["fallback"]:
        state = "native FP8 rejected, independently qualified Triton FP8 active" if rec["moe_fp8_active"] else "FP8 MoE INACTIVE"
        print(f"  {state}, using {rec['dispatch']}: {rec['fallback']}", flush=True)
    if rec["fp8"]:
        print(f"  trunk {rec['fp8']['mode']}, layers={rec['fp8']['converted_count']}, "
              f"probe notes={rec['fp8']['fallback']}", flush=True)


def _release():
    torch.compiler.reset()
    gc.collect()
    torch.cuda.empty_cache()


def run_suite(config, device, steps, warmup, triton_sinkhorn, allow_triton_fp8):
    info = census(config)
    modes, target = (PRODUCTION, 170_000) if config else (ARENA, 200_000)
    print(f"\n{info['arm']} {json.dumps(info)}", flush=True)
    print(f"{steps} updates including {warmup} warmup. Timing excludes input and mask preparation. "
          "Peak memory includes model, gradients, optimizer and capture.", flush=True)
    cache, records = {}, []
    fused_checked = False
    baseline = None
    with production_context(config) if config else contextlib.nullcontext():
        for mode in modes:
            print(f"Starting {mode.name}", flush=True)
            try:
                key = mode.graph, mode.fp8_moe
                if key not in cache:
                    cache[key] = ops.qualify_grouped(
                        device, info["experts"], info["d"], info["width"], info["top_k"],
                        info["batch"] * info["context"], gated=info["gated_experts"],
                        fp8=mode.fp8_moe, graph=mode.graph, compile_model=True,
                    )
                    if mode.fp8_moe and cache[key].path == "triton_bf16" and allow_triton_fp8:
                        print("  Native grouped FP8 unavailable. Qualifying Triton FP8 separately.",
                              flush=True)
                        cache[key] = ops.qualify_triton_fp8(cache[key], info["top_k"])
                    print(f"  {cache[key].path} qualification {cache[key].cases}", flush=True)
                if mode.fused and not fused_checked:
                    _check_fused(device, info["d"])
                    fused_checked = True
                _release()
                row = _measure(mode, config, device, cache[key], cache[False, False],
                               steps, warmup, triton_sinkhorn)
                if mode is modes[0]:
                    baseline = row
                compare(row, baseline, bool(mode.recipe))
                row["target_tok_s"] = target
                row["target_met"] = row["tok_s"] >= target
                _print_result(row, target)
                if row is not baseline:
                    row.pop("_samples")
                records.append(row)
            except Exception as exc:
                # A sticky device error must not be hidden by another run.
                torch.cuda.synchronize(device)
                reason = f"{type(exc).__name__}: {str(exc)[:2400]}"
                print(f"[{mode.name}] FAILED {reason}", flush=True)
                records.append(dict(name=mode.name, error=reason))
                if baseline is None:
                    print("Baseline unavailable. No unpaired comparisons.", flush=True)
                    break
            finally:
                _release()
    if baseline is not None:
        baseline.pop("_samples")
    return dict(census=info, records=records)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="CPU/meta census only, no device queries")
    parser.add_argument("--suite", choices=("all", "arena", "production"), default="all")
    parser.add_argument("--arena-steps", type=int, default=60)
    parser.add_argument("--arena-warmup", type=int, default=20)
    parser.add_argument("--production-steps", type=int, default=10)
    parser.add_argument("--production-warmup", type=int, default=3)
    parser.add_argument("--production-layout", choices=("swiglu-576", "relu2-864"), default="swiglu-576")
    parser.add_argument("--no-block-checkpoint", action="store_true", help="production only, higher VRAM")
    parser.add_argument("--triton-sinkhorn", action="store_true", help="opt into fused row/column updates")
    parser.add_argument("--native-fp8-only", action="store_true",
                        help="if native grouped FP8 fails, retain the graph-safe BF16 backend")
    parser.add_argument("--json", action="store_true", help="also print complete machine-readable results")
    args = parser.parse_args(argv)
    for name in ("arena", "production"):
        if not 0 <= getattr(args, f"{name}_warmup") < getattr(args, f"{name}_steps"):
            parser.error(f"{name} requires 0 <= warmup < steps")
    return args


def main(argv=None):
    args = parse_args(argv)
    gated = args.production_layout == "swiglu-576"
    prod = ProductionConfig(gated_experts=gated, expert_width=576 if gated else 864,
                            checkpoint_blocks=not args.no_block_checkpoint)
    suites = []
    if args.suite in ("arena", "all"):
        suites.append((None, args.arena_steps, args.arena_warmup))
    if args.suite in ("production", "all"):
        suites.append((prod, args.production_steps, args.production_warmup))
    if args.dry_run:
        for c, steps, warmup in suites:
            print(json.dumps(dict(census=census(c), steps=steps, warmup=warmup,
                                  modes=[r.name for r in (PRODUCTION if c else ARENA)])))
        return 0
    if not torch.version.cuda or not ops.HAS_TRITON:
        raise SystemExit("CUDA PyTorch and Triton required. Use --dry-run for the CPU census.")
    if torch.cuda.get_device_capability() != (12, 0):
        raise SystemExit("This benchmark targets sm_120 only.")
    device = torch.device("cuda", torch.cuda.current_device())
    print(f"GPU={torch.cuda.get_device_name(device)} torch={torch.__version__} "
          f"triton={ops.triton.__version__} CUDA={torch.version.cuda}", flush=True)
    torch.set_float32_matmul_precision("highest")
    results = [run_suite(c, device, steps, warmup, args.triton_sinkhorn, not args.native_fp8_only)
               for c, steps, warmup in suites]
    if args.json:
        print(json.dumps(results, allow_nan=False), flush=True)
    bad = [row["name"] for suite in results for row in suite["records"]
           if "error" in row or not (row["within_vram"] and row["parity_ok"] and row["capture_verified"])]
    if bad:
        print(f"Review the failed or unverified rows: {bad}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
