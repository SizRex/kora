"""Synchronized component timing, separate from the real-step comparison.

The comparisons reuse weights, actual first-batch document offsets and token
histories. Timings include the Python and stream drain for each region. Do
not add them up to infer a step time.
"""

import argparse
import gc
import os
import statistics
import sys
import time
import traceback

sys.dont_write_bytecode = True
import torch
import torch.nn.functional as F

import arena_cache
import bench_rocm_pass3 as be
import rocm_copy_pass3 as cp
import rocm_fast_pass3 as f
from rocm_kernels_pass3 import WORK, check, dump


def profile(name, preset, n, s):
    be.qualified(name, preset, 6)
    x, y = s.get(0, "cuda")
    x, y = x[:6], y[:6]
    offsets = f.p2.document_offsets(s.x[0, :6], 16384, "cuda")
    step = f.make(name, preset, 6)
    model = step.model
    with torch.no_grad():
        a, b = f.core.history_ids(x, None)
        rel, mask = f.core.masks(x, None, None)
        z = model.emb(x)
        z = F.rms_norm(z, (512,), eps=1.0e-5).contiguous()
        streams = f.frontier.seed_streams(z, 2)
        rope = tuple(v[rel].unsqueeze(-2) for v in model.rope.unbind())
        draws = torch.rand(x.shape, device="cuda")
        anchor = z.new_tensor(0.08)
        layer = model.layers[4]
        reader = model.semantic["3"]
        route = model.depth["4"]
        v0 = torch.randn(6, 4, 1024, 64, device="cuda", dtype=torch.bfloat16)
        depthbank = torch.randn(6, 1024, 2, 512, device="cuda")
        x0 = model.layers[0]
    z.requires_grad_()
    streams.requires_grad_()
    depthbank.requires_grad_()
    v0.requires_grad_()
    record = {}

    def time_region(key, run, params, count=n):
        data = []
        params = list(params)
        for i in range(count + 2):
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = run()
            torch.cuda.synchronize()
            u = time.perf_counter()
            if isinstance(result, torch.Tensor):
                result = (result,)
            if not i:
                grads = tuple(torch.ones_like(t) for t in result)
                torch.cuda.synchronize()
                u = time.perf_counter()
            g = torch.autograd.grad(result, params, grads)
            torch.cuda.synchronize()
            end = time.perf_counter()
            if i >= 2:
                data.append(((u - t) * 1000, (end - u) * 1000, (end - t) * 1000))
            if i == 0:
                for t0 in g:
                    check(torch.isfinite(t0).all().item(), f"nonfinite isolated {key}")
            del result, g
        record[key] = dict(zip(("fwd", "bwd", "joint"), [statistics.median(v) for v in zip(*data)]))
        print(key, *(round(x, 3) for x in record[key].values()), flush=True)

    with step.execute():
        for key, l in (("shared_mlp", layer), ("dense_mlp", x0)):
            time_region(key, lambda layer=l: layer.mlp(z), [z, l.up.weight, l.down.weight])
        qkv = [z, layer.q.weight, layer.kv.weight, layer.qn.weight, layer.kn.weight, v0, route.value_logits]
        time_region("qkv", lambda: f.p2._project_qkv(layer, z, rope, v0, route), qkv)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            q, k, v = [
                w.transpose(1, 2).reshape(-1, w.size(1), 64).contiguous().requires_grad_()
                for w in f.p2._project_qkv(layer, z, rope, v0, route)
            ]
        time_region("attention", lambda: f.p2._Flash.apply(q, k, v, offsets, 1024), [q, k, v])
        if preset == "p3":
            import attention_pass3 as att
            import rocm_trunk_pass3 as trunk

            span = att.spans(x)
            time_region("native_gqa", lambda: att.Attention.apply(q, k, v, span), [q, k, v])
            time_region(
                "native_entry",
                lambda: trunk.entry(layer, 0, streams, rel, change=z, before=z),
                [streams, z, layer.hc[0].proj.weight, layer.pre.weight, layer.canon[0].weight],
            )
            time_region(
                "native_mlp",
                lambda: layer.down(trunk.Square.apply(layer.up(z))),
                [z, layer.up.weight, layer.down.weight],
            )
        time_region(
            "norm_canon",
            lambda: layer.canon[0](layer.pre(z), rel),
            [z, layer.pre.weight, layer.canon[0].weight],
        )
        time_region(
            "semantic", lambda: reader(z, {}, model.bank), [z, *reader.parameters(), *model.bank.parameters()]
        )
        time_region(
            "semantic_score",
            lambda: reader.scores(z, model.bank)[:3],
            [z, reader.query.weight, reader.log_tau, model.bank.k1, model.bank.k2, model.bank.u],
        )
        with torch.no_grad():
            left, right, term, _ = reader.scores(z, model.bank)
            addr, probs = reader.select(left, right, term)
            idx = (addr.transpose(0, 1).reshape(6, 1024, 4, 4) + reader.offset).contiguous()
            prob = probs.transpose(0, 1).reshape(6, 1024, 4, 4).contiguous().requires_grad_()
        left, right, term = [v.detach().requires_grad_() for v in (left, right, term)]
        time_region("select", lambda: reader.select(left, right, term)[1], [left, right, term])
        time_region(
            "weighted_read",
            lambda: (model.bank.values(idx) * prob[..., None]).sum(-2),
            [model.bank.values.weight, prob],
        )
        time_region(
            "depth", lambda: route(z, depthbank)[0], [z, depthbank, route.query, route.identity_logit]
        )
        time_region(
            "start_hc",
            lambda: f.p2._stage(layer.hc[0], streams, strip=16, change=z, before=z),
            [streams, z, layer.hc[0].proj.weight],
        )

        def routed():
            info = __import__("v11_moe").selection(
                z.reshape(-1, 512), layer.experts.router.weight, layer.experts.bias
            )
            return f.p2.grouped(
                z.reshape(-1, 512), info[0], layer.experts.up, layer.experts.down, sorted_output=True
            )[0][0]

        time_region("experts", routed, [z, layer.experts.up, layer.experts.down])

        def pointer():
            if preset == "p3":
                p = cp.pointer(model.pointer, z, x, a, b, rel, y, draws, tile=model._copy_tile)
                return p["pre_gate"], p["target_mass_tensor"]
            p = model.pointer(z, x, a, b, mask, None, draws)
            return p["pre_gate"], f.core.target_mass(p, y)

        ptr_params = [z] + [p for k, p in model.pointer.named_parameters() if k != "confidence"]
        time_region("copy", pointer, ptr_params)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pg, mass = pointer()
        pg, mass = pg.detach().requires_grad_(), mass.detach().requires_grad_()
        weight = model.emb.weight[:16384]
        guard = model.pointer.confidence
        enabled = (rel > 0) & (draws >= 0.10)

        def ce():
            if preset == "p3":
                ptr = dict(pre_gate=pg, target_mass_tensor=mass, enabled=enabled, guard_weight=guard)
                return cp.linear_ce(z, weight, y, ptr, anchor, 0.0001, model._ce_tile)[0]
            base, peak, penalty = f.p2.hip_ce(z, weight, y, 6144, True, 0.0001)
            g = pg + guard * ((peak.clamp(-12.0, 0.0) + 3.0) / 3.0)
            return (f.core.mix_nll(base, mass, g, enabled) + penalty + base * 0.08).mean()

        time_region("ce", ce, [z, weight, pg, mass, guard])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Champion")
    parser.add_argument("--presets", nargs="+", default=["p2", "p3"])
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--out", default=WORK / "component_costs.json")
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    arena_cache.select_cache(args)
    s = f.schedule()
    f.prepare_device()
    out = {}
    for preset in args.presets:
        print(preset, "region fwd bwd joint")
        out[preset] = profile(args.model, preset, args.n, s)
        dump(args.out, out)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    rc = 1
    try:
        main()
        rc = 0
    except SystemExit as exc:
        rc = int(exc.code or 0)
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
