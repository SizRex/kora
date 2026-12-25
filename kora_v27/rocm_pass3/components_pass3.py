"""Independent, synchronized VJP tests for the native training path."""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import traceback

import torch

import arena_cache
import check_rocm_pass3 as c
import rocm_copy_pass3 as cp
from rocm_kernels_pass3 import WORK, build_id, check, dump, qualified_path

f = c.fast


def vjp(y, names):
    params = list(names.values())
    values = torch.autograd.grad(y, params, allow_unused=False)
    return c.cpu_snapshot(zip(names, values, strict=True))


def pointer_test(model, x, y):
    m = model.pointer
    b, t = x.shape
    a, p = f.core.history_ids(x, None)
    rel, mask = f.core.masks(x, None, None)
    h = torch.randn((b, t, 512), device="cuda", requires_grad=True)
    draws = torch.rand(b, t, device=x.device)
    # Force nonzero second-head, lift, recency, self and sharpness derivatives.
    if m.heads == 2:
        with torch.no_grad():
            m.head_ctrl.weight.uniform_(-0.006, 0.006)
            m.self_bias_1.fill_(0.13)
            m.w_sharp.copy_(torch.tensor([0.13, -0.17], device="cuda"))
            m.u_cmp.copy_(torch.tensor([0.15, -0.12, 0.27], device="cuda"))
    names = {"hidden": h, **dict(m.named_parameters())}
    names.pop("confidence")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref = m(h, x, a, p, mask, None, draws)
        actual = cp.pointer(m, h, x, a, p, rel, y, draws)
        ref["target_mass"] = f.core.target_mass(ref, y)
    check(torch.equal(ref["enabled"], actual["enabled"]), "copy enabled")
    out = {}
    for key in ("pre_gate", "target_mass", "lam", "lift", "pi0"):
        if key in ref:
            out[key] = c.metrics(c.cpu_snapshot([(key, actual[key])]), c.cpu_snapshot([(key, ref[key])]))
    scale = 1.0 / math.sqrt(x.numel())
    u, v = [torch.randn_like(draws) * scale for _ in range(2)]
    g = vjp((actual["pre_gate"] * u + actual["target_mass_tensor"] * v).sum(), names)
    r = vjp((ref["pre_gate"] * u + ref["target_mass"] * v).sum(), names)
    out["gradient"] = c.metrics(g, r, detail=True)
    print(
        "copy",
        m.heads,
        "out",
        {k: round(s["max_diff"], 7) for k, s in out.items()},
        "rel",
        out["gradient"]["relative_l2"],
        "cos",
        out["gradient"]["cosine"],
        flush=True,
    )
    print(
        "worst",
        sorted(out["gradient"]["per_tensor_max_rel_cos"].items(), key=lambda z: -z[1][1])[:4],
        flush=True,
    )
    check(
        out["gradient"]["relative_l2"] < 0.015
        and out["gradient"]["cosine"] > 0.999
        and out["target_mass"]["max_diff"] < 2.0e-5
        and out["pre_gate"]["max_diff"] < 0.004,
        "copy forward or backward mismatch",
    )
    return out


def ce_test(model, y):
    # Positive, exact zero and tiny copy mass, dropped pointers and ignored labels.
    anchor = torch.tensor(0.057, device="cuda")
    guard = model.pointer.confidence
    weight = model.emb.weight[:16384]
    h = torch.randn(*y.shape, 512, device="cuda", requires_grad=True)
    pre = torch.randn(y.shape, device="cuda", requires_grad=True)
    mass = torch.rand(y.shape, device="cuda")
    mass[:, ::3] = 0.0
    mass[:, 1::7] = 1.0e-20
    mass.requires_grad_()
    enabled = torch.rand(y.shape, device="cuda") > 0.3
    ptr = dict(pre_gate=pre, enabled=enabled, guard_weight=guard, target_mass_tensor=mass)
    names = dict(hidden=h, weight=weight, pre=pre, mass=mass, confidence=guard)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        test, _parts = cp.linear_ce(h, weight, y, ptr, anchor, 1.0e-4)
        base, peak, z = f.core.chunked_ce(h, weight, y, 1024, True, z_loss=1.0e-4)
        g = pre + guard * ((peak.detach().clamp(-12.0, 0.0) + 3.0) / 3.0)
        mix = f.core.mix_nll(base, mass, g, enabled).masked_fill(y < 0, 0.0)
        den = (y >= 0).sum().clamp_min(1)
        ref = (mix + z).sum() / den + anchor * (base.sum() / den)
    actual, expected = vjp(test, names), vjp(ref, names)
    out = dict(
        loss=abs(float(test.detach()) - float(ref.detach())),
        peak=float((ptr["log_p_max"] - peak.clamp(-12.0, 0.0)).abs().max()),
        gradient=c.metrics(actual, expected, detail=True),
    )
    print("CE", out["loss"], out["peak"], out["gradient"]["per_tensor_max_rel_cos"], flush=True)
    check(
        out["loss"] < 5.0e-6
        and out["peak"] < 1.0e-5
        and all(v[1] < 0.012 for v in out["gradient"]["per_tensor_max_rel_cos"].values()),
        "CE mismatch",
    )
    return out


def optimizer_test(model):
    from v11_optim import balance_direction

    import rocm_kernels_pass3 as kernels
    import rocm_optim_pass3 as opt

    out = {}
    z = torch.randn(2, 512, 576, device="cuda", dtype=torch.bfloat16)
    gram = torch.bmm(z, z.mT)
    gram = (gram.float() / 576).bfloat16()
    coeff = torch.tensor([[1.0, 2.0], [-4.775, -1.25], [2.0315, 0.375]], device="cuda")
    for mode in (0, 1):
        actual = torch.empty_like(gram)
        kernels.launch("gram_poly", (36, 2, 1), actual, gram, coeff, mode)
        if mode:
            ref = (
                gram.float() * coeff[1, :, None, None]
                + torch.bmm(gram, gram).float() * coeff[2, :, None, None]
            ).bfloat16()
        else:
            ref = torch.baddbmm(gram, gram, gram, alpha=2.0315, beta=-4.775)
        row = c.metrics({"g": actual.cpu()}, {"g": ref.cpu()})
        print("Gram", mode, row["max_diff"], row["relative_l2"], flush=True)
        check(row["relative_l2"] < 0.006, "Gram mismatch")
        out["gram_" + str(mode)] = row
    for cols in (16 if model.has_skiphash else 64, 512):
        shape = (197, cols)
        w = torch.randn(shape, device="cuda") * 0.02
        m = torch.randn_like(w) * 0.002
        g = torch.randn_like(w) * 0.01
        m[:4].zero_()
        g[:4].zero_()
        m[4:7] *= 1.0e-6
        g[4:7] *= 1.0e-6
        old = w.clone()
        expected = m.clone().lerp_(g, 0.05)
        target = balance_direction(torch.lerp(g, expected, 0.95))
        opt.balanced_matrix(w, g, m, 0.95, 0.1)
        check(torch.equal(w[:4], old[:4]) and torch.equal(w[4:7], old[4:7]), "inactive table rows")
        diff = c.metrics({"step": ((old - w) / 0.1).cpu()}, {"step": target.cpu()})
        moment = c.metrics({"mom": m.cpu()}, {"mom": expected.cpu()})
        print("balance", cols, diff["relative_l2"], moment["max_diff"], flush=True)
        check(diff["relative_l2"] < 3.0e-6 and moment["max_diff"] < 1.0e-8, "balanced update mismatch")
        out["balance_" + str(cols)] = dict(direction=diff, momentum=moment)
    return out


def trunk_test(model, x):
    from unittest.mock import patch

    import rocm_fast as p2
    import rocm_trunk_pass3 as trunk

    b, t = x.shape
    n = b * t
    rel, _ = f.core.masks(x, None, None)
    layer = model.layers[3]
    layer._hc_strip = 16
    ans = {}
    for mode in (0, 1):
        hc = layer.hc[mode]
        norm = layer.pre if not mode else layer.post
        canon = layer.canon[mode]
        canon._window_rows = 16
        with torch.no_grad():
            canon.weight.uniform_(-0.25, 0.25)
            norm.weight.uniform_(0.6, 1.4)
        src = torch.randn(b, t, 2, 512, device="cuda", requires_grad=True)
        if not mode:
            before = f.frontier.read_streams(src)
            change = torch.randn_like(before, requires_grad=True)
            args = dict(change=change, before=before)
            prev = delta = None
        else:
            prev = torch.rand(4, n, device="cuda", requires_grad=True)
            delta = torch.randn(b, t, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            args = dict(prev=prev, delta=delta)
        names = dict(
            x=src,
            **{k: v for k, v in args.items() if k != "before"},
            projection=hc.proj.weight,
            norm=norm.weight,
            taps=canon.weight,
        )
        h, ctrl, mid = p2._stage(hc, src, **args)
        ref = (p2.canon_forward(canon, norm(h), rel), ctrl, mid)
        test = trunk.entry(layer, mode, src, rel, **args)
        inputs = list(names.values())
        dy = tuple(torch.randn_like(v) for v in ref)
        ga = torch.autograd.grad(test, inputs, dy, retain_graph=True)
        gb = torch.autograd.grad(ref, inputs, dy)
        a = c.metrics(
            c.cpu_snapshot(zip(("z", "ctrl", "mid"), test)),
            c.cpu_snapshot(zip(("z", "ctrl", "mid"), ref)),
            detail=True,
        )
        g = c.metrics(c.cpu_snapshot(zip(names, ga)), c.cpu_snapshot(zip(names, gb)), detail=True)
        print("HC", mode, a["relative_l2"], g["relative_l2"], g["cosine"], flush=True)
        check(a["relative_l2"] < 2.0e-6 and g["relative_l2"] < 0.0005, "HC derivative mismatch")
        ans["middle" if mode else "start"] = dict(output=a, gradient=g)
    pre = torch.randn(n, 1102, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ref = torch.relu(pre).square()
    actual = trunk.Square.apply(pre)
    grad = torch.randn_like(pre)
    check(
        torch.equal(actual, ref)
        and torch.equal(torch.autograd.grad(ref, pre, grad)[0], torch.autograd.grad(actual, pre, grad)[0]),
        "MLP square VJP",
    )
    ans["square_exact"] = True
    x0 = torch.randn(n, 512, device="cuda", requires_grad=True)
    e = layer.experts
    ids = torch.randint(0, 12, (n, 2), dtype=torch.long, device="cuda")
    # Explicit empty groups, duplicate choices and a heavily skewed tail.
    ids[: n // 2] = 0
    ids.clamp_max_(9)
    names = dict(x=x0, up=e.up, down=e.down)
    ref = p2.grouped(x0, ids, e.up, e.down)[0]
    with patch.object(p2, "_Grouped", trunk.SquaredExperts):
        act = p2.grouped(x0, ids, e.up, e.down)[0]
    grad = torch.randn_like(act)
    test_grad = torch.autograd.grad(act, list(names.values()), grad)
    ref_grad = torch.autograd.grad(ref, list(names.values()), grad)
    check(
        torch.equal(ref, act) and all(torch.equal(a, b) for a, b in zip(test_grad, ref_grad)),
        "grouped WMMA epilogue mismatch",
    )
    ans["expert_exact"] = True
    return ans


def semantic_test(b, reader, bank):
    import semantic_pass3 as sp

    z = torch.randn(b, c.SHAPES[b], 512, device="cuda", requires_grad=True)
    a = reader.scores(z, bank)[:3]
    v = sp.scores(reader, z, bank)[:3]
    check = torch.testing.assert_close
    for t, r in zip(v, a):
        check(t, r, rtol=0, atol=0)
    dy = [torch.randn_like(t) for t in a]
    inputs = dict(z=z, m=reader.query.weight, tau=reader.log_tau, k1=bank.k1, k2=bank.k2, u=bank.u)
    g1, g2 = [
        c.cpu_snapshot(zip(inputs, torch.autograd.grad(vals, list(inputs.values()), dy))) for vals in (v, a)
    ]
    dg = c.metrics(g1, g2, detail=True)
    print("product", dg["relative_l2"])
    c.check(dg["relative_l2"] < 3e-6, "key gradients")
    rows = {}
    for ties in ("zero", "ties", "random", "actual"):
        if ties == "zero":
            data = [torch.zeros_like(t) for t in a]
        elif ties == "ties":
            data = [torch.randint(0, 7, t.shape, device="cuda").float() for t in a]
        elif ties == "random":
            data = [torch.randn_like(t) for t in a]
        else:
            data = [t.detach().contiguous() for t in a]
        data = [t.requires_grad_() for t in data]
        ids, prob = reader.select(*data)
        got, raw = sp.Select.apply(*data, reader.b1, reader.b2)
        p = raw.softmax(-1)
        diff = int((ids != got).sum())
        print(
            ties,
            diff,
            ids.numel(),
            float((p - prob).abs().max().detach()),
            "set",
            int((ids.sort(-1)[0] != got.sort(-1)[0]).sum()),
        )
        if diff:
            mismatch = torch.nonzero((ids != got).any(-1))[0].cpu().tolist()
            j, k = mismatch
            print(mismatch, ids[j, k].detach().cpu().tolist(), got[j, k].detach().cpu().tolist())
        rows[ties] = diff
        c.check(diff == 0, "address discrepancy")
        check(p, prob, rtol=0, atol=0)
        dy = torch.randn_like(p)
        g1, g2 = [torch.autograd.grad(vals, data, dy) for vals in (p, prob)]
        for t, r in zip(g1, g2):
            check(t, r, rtol=1.0e-6, atol=1.0e-6)
    idx = ids.transpose(0, 1).reshape(*z.shape[:2], 4, 4)
    p = prob.detach().transpose(0, 1).reshape_as(idx).requires_grad_()
    w = bank.values.weight
    ref = (bank.values(idx + reader.offset) * p[..., None]).sum(-2).flatten(-2)
    out = sp.WeightedRead.apply(w, idx, p, reader.offset)
    print("read", float((ref - out).abs().max().detach()))
    check(out, ref, rtol=1.0e-6, atol=1.0e-7)
    g = torch.randn_like(out)
    g1, g2 = [torch.autograd.grad(vals, [w, p], g) for vals in (out, ref)]
    for t, r in zip(g1, g2):
        check(t, r, rtol=1.0e-5, atol=1.0e-6)
    return dict(product=dg, addresses=rows, read_max=float((ref - out).abs().max().detach()))


def attention_test(model, x):
    import attention_pass3 as att
    import rocm_trunk_pass3 as trunk

    b, t = x.shape
    n = b * t
    layer = model.layers[3]
    layer._routed_trunk = layer._split_dz = True
    layer._qkv_grad_rows = 2048
    route = model.depth["3"]
    rel, _ = f.core.masks(x, None, None)
    rope = tuple(p[rel].unsqueeze(-2) for p in model.rope.unbind())
    z = torch.randn(b, t, 512, device="cuda", requires_grad=True)
    init = torch.randn(b, 4, t, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q, k, v, gate = trunk.prepare_qkv(layer, z, rope, init, route)
        ref = f.p2._project_qkv(layer, z, rope, init, route)
        q0, k0, v0 = [u.transpose(1, 2).reshape(-1, u.size(1), 64).contiguous() for u in ref]
        g0 = layer.output_gate(z).sigmoid().reshape(n, 8)
    check(all(torch.equal(u, r) for u, r in zip((q, k, v, gate), (q0, k0, v0, g0))), "QKV or gate mismatch")
    span = att.spans(x)
    out = att.Attention.apply(q, k, v, span, gate)
    std = att.Attention.apply(q0, k0, v0, span) * g0[..., None]
    check(torch.equal(out, std), "attention gate mismatched")
    grad = torch.randn_like(out)
    params = dict(
        z=z,
        v0=init,
        q=layer.q.weight,
        kv=layer.kv.weight,
        gate=layer.output_gate.weight,
        qn=layer.qn.weight,
        kn=layer.kn.weight,
        logits=route.value_logits,
    )
    d, r = [
        c.cpu_snapshot(zip(params, torch.autograd.grad(a, list(params.values()), grad))) for a in (out, std)
    ]
    result = c.metrics(d, r, detail=True)
    print("gate", result["max_diff"], result["relative_l2"], flush=True)
    check(result["relative_l2"] < 0.0005, "joint projection gradients")
    cu = f.p2.document_offsets(x.cpu().numpy(), 16384, "cuda")
    q, k, v = (u.detach().requires_grad_() for u in (q, k, v))
    ours = att.Attention.apply(q, k, v, span)
    theirs = f.p2._Flash.apply(q, k, v, cu, t)
    g, r = (torch.autograd.grad(a, (q, k, v), grad) for a in (ours, theirs))
    stats = {}
    for name, u, expected in zip(("out", "dq", "dk", "dv"), (ours, *g), (theirs, *r)):
        row = c.metrics({name: u.detach().cpu()}, {name: expected.detach().cpu()})
        check(row["relative_l2"] < 0.015 and row["cosine"] > 0.999, ("attention", name, row))
        stats[name] = row
    return dict(gqa=stats, combined_projection=result, outputs_exact=True)


def router_depth_test(model, x):
    import v11_moe as moe

    import rocm_trunk_pass3 as tr

    h = torch.randn(*x.shape, 512, device="cuda", requires_grad=True)
    route = model.depth["4"]
    results = {}
    for k in (1, 2, 3, 4):
        bank = torch.randn(*x.shape, k, 512, device="cuda", requires_grad=True)
        args = h, bank, route.query, route.identity_logit
        ref, p = f.p2._Route.apply(*args, True)
        y, q, out = tr.Depth.apply(*args, False)
        check(torch.equal(p, q) and torch.equal(y, ref), "depth forward")
        g = torch.randn_like(h)
        inc = torch.randn_like(bank)
        target = torch.autograd.grad(ref, args, g)
        actual = torch.autograd.grad((y, out), args, (g, inc))
        d = c.metrics(
            c.cpu_snapshot(zip(("x", "bank", "q", "id"), actual)),
            c.cpu_snapshot(zip(("x", "bank", "q", "id"), (target[0], target[1] + inc, *target[2:]))),
        )
        check(d["max_diff"] == 0.0, ("depth bank VJP", k, d))
        results[str(k)] = d
    data = h.view(-1, 512)
    weight = model.layers[3].experts.router.weight
    names = {"x": data, "router": weight}
    bias = torch.randn(12, device="cuda") * 0.01
    new = tr.router(moe.selection, model)
    for tied in (True, False):
        bias0 = torch.zeros_like(bias) if tied else bias
        w = torch.zeros_like(weight, requires_grad=True) if tied else weight
        orig = moe.selection(data, w, bias0)
        got = new(data, w, bias0)
        check(all(torch.equal(t, r) for t, r in zip(got, orig)), "routing order, logits or margin")
        dy = torch.randn_like(got[1])
        a, b = [torch.autograd.grad(r[1], (data, w), dy) for r in (got, orig)]
        d = c.metrics(c.cpu_snapshot(zip(names, a)), c.cpu_snapshot(zip(names, b)))
        check(d["relative_l2"] < 3.0e-6, ("router VJP", d))
        results["tied" if tied else "random"] = d
    return results


def inputs(s, b):
    t = c.SHAPES[b]
    x, y = s.get(0, "cpu")
    x, y = x[:b, :t].contiguous(), y[:b, :t].contiguous()
    # Real prefixes with repeated sources and BOS on both sides of tile edges.
    x[0, 1:13] = torch.tensor([2, 4, 2, 4, 3, 2, 4, 2, 4, 5, 4, 3])
    x[0, 13:16] = 16384
    x[1, 0] = 42
    for j in (31, 60, 255, 256, 257, 510, 512, 767, 769, t - 3):
        if j < t:
            x[1, j] = 16384
    y[0, 1:13] = 4
    y[:, ::19] = -100
    return x.cuda(), y.cuda()


def run(s, b, name):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, _ = f.model_and_optimizer(name, "cuda")
    x, y = inputs(s, b)
    out = {}
    with c.isolated(True) as (guard, fence):
        a, p = f.core.history_ids(x, None)
        for t in (a, p, x):
            check(0 <= int(t.min()) <= int(t.max()) <= 16385, "IDs")
        native = cp.static_memory(model.memory, a, p, x, torch.ones(b, 1, 1, device="cuda"))
        actual = model.memory(a, p, x, torch.ones(b, 1, 1, device="cuda"))
        check(torch.equal(native, actual), "hash addresses")
        out["engram_exact"] = True
        out["pointer"] = pointer_test(model, x, y)
        out["ce"] = ce_test(model, y)
        out["optimizer"] = optimizer_test(model)
        out["trunk"] = trunk_test(model, x)
        out["semantic"] = semantic_test(b, model.semantic["3"], model.bank)
        out["attention"] = attention_test(model, x)
        out["router_depth"] = router_depth_test(model, x)
    out.update(
        hip=guard.report,
        aten=fence.report,
        peak_gib=torch.cuda.max_memory_allocated() / f.GIB,
        max_hip_ms=max(v["max_ms"] for v in guard.report.values()),
    )
    print(name, b, "max HIP", out["max_hip_ms"], "peak GiB", out["peak_gib"], flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b", type=int, required=True, choices=c.SHAPES)
    parser.add_argument("--models", nargs="+", default=list(f.MODELS), choices=f.MODELS)
    arena_cache.add_cache_argument(parser)
    args = parser.parse_args()
    arena_cache.select_cache(args)
    s = f.schedule()
    c.static()
    qualified_path()
    out = dict(
        build_id=build_id(),
        engine_hash=c.kernels.engine_hash(),
        device=f.prepare_device(),
        canary=c.canary(),
        runs={},
    )
    for name in args.models:
        out["runs"][name] = run(s, args.b, name)
        dump(WORK / f"components_{args.b}.json", out)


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
