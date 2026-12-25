"""Local differential checks for training kernels and the original arena arms."""

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True


def compare(x, reference, limit=1.e-5):
    a, b = x.detach().float(), reference.detach().float()
    diff = a - b
    result = dict(relative=float(diff.norm()/b.norm().clamp_min(1.e-10)), max_abs=float(diff.abs().max()))
    if not result["relative"] <= limit:
        raise AssertionError((result, limit, tuple(a.shape)))
    return result


def compare_grads(a, b, inputs, limit=1.e-5):
    grad = torch.randn_like(a)
    actual = torch.autograd.grad(a, inputs, grad, retain_graph=True)
    reference = torch.autograd.grad(b, inputs, grad)
    return [compare(x, y, limit) for x, y in zip(actual, reference, strict=True)]


def components():
    torch.manual_seed(4829)
    results = {}
    kw = dict(device="cuda", requires_grad=True)
    ids = torch.randint(0, 16384, (3, 137), device="cuda")
    ids[:, [0, 2, 8, 41, 79, 80, 84, 105]] = lab.v11_core.BOS
    rel, _ = lab.v11_core.masks(ids, None, None)
    a = lab.v11_frontier.CanonConv(512).cuda()
    with torch.no_grad():
        a.weight.normal_()
    x = torch.randn(3, 137, 512, **kw)
    y = fast.canon_forward(a, x, rel)
    ref = a(x, rel)
    results["canon"] = dict(output=compare(y, ref, 0), gradients=compare_grads(y, ref, (x, a.weight)))
    with torch.no_grad():
        bad = x.clone()
        bad[:, :79] = 100.
        bad[:, 105:] = -100.
        probe = fast.canon_forward(a, bad, rel)
        results["canon"]["bos_and_future"] = compare(probe[:, 79:105], y[:, 79:105], 0)
    x = torch.randn(3, 137, 2, 512, **kw)
    p, w0, w1 = [torch.rand(3, 137, 1, **kw) for _ in range(3)]
    y = fast._ReadHC.apply(x, p)
    ref = p*x[..., 0, :] + (1.-p)*x[..., 1, :]
    results["hc_read"] = dict(output=compare(y, ref, 0), gradients=compare_grads(y, ref, (x, p)))
    for dt in (torch.float32, torch.bfloat16):
        delta = torch.randn(3, 137, 512, dtype=dt, **kw)
        y = fast._WriteHC.apply(x, p, w0, w1, delta)
        ref = lab.v11_frontier.HyperConnection.write(x, (p, w0, w1), delta)
        results["hc_write_"+str(dt)] = dict(output=compare(y, ref, 0),
            gradients=compare_grads(y, ref, (x, p, w0, w1, delta), 1.e-5))
    logits = torch.randn(271, 16384, dtype=torch.bfloat16, **kw)
    labels = torch.randint(0, 16384, (271,), device="cuda")
    labels[::9] = -100
    nll, peak, z = fast._Vocab.apply(logits, labels, 1.e-4)
    lp = logits.float().log_softmax(-1)
    target = F.nll_loss(lp, labels, reduction="none")
    penalty = (logits.float().logsumexp(-1).square()*1.e-4).masked_fill(labels < 0, 0.)
    results["vocab"] = dict(nll=compare(nll, target), peak=compare(peak, lp.detach().amax(-1)),
                            penalty=compare(z, penalty),
                            gradients=compare_grads(nll + z, target + penalty, (logits,), .001))
    assert not peak.requires_grad and not nll[::9].any() and not z[::9].any()
    for k in range(1, 5):
        h = torch.randn(2, 73, 512, **kw)
        keys = torch.randn(2, 73, k, 512, **kw)
        route = lab.v11_core.DepthRoute(lab.v11_models.Config()).cuda()
        a, w = fast.depth_forward(route, h, keys)
        b, wr = route(h, keys)
        results["depth_"+str(k)] = dict(output=compare(a, b, 0), weight=compare(w, wr, 0),
            gradients=compare_grads(a, b, (h, keys, route.query, route.identity_logit), 2.e-5))
    for label, balanced in [("collapsed", False), ("uneven", True)]:
        n = 521
        x = torch.randn(n, 512, **kw)
        up = torch.randn(12, 576, 512, **kw)
        down = torch.randn(12, 512, 576, **kw)
        ids = torch.randn(n, 12, device="cuda").topk(2).indices
        if not balanced:
            ids[:, 0], ids[:, 1] = 3, 7
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref, c, _, _ = fast.compact(x, ids, up, down, 256)
            y, cnt, _, _ = fast.compact(x, ids, up, down, 256, True)
        assert torch.equal(c, cnt) and int(c.sum()) == 2*n
        results["compact_"+label] = dict(output=compare(y, ref, 0),
            gradients=compare_grads(y, ref, (x, up, down), 1.e-6))
    return results


def flash_check():
    import numpy as np
    from rocm_fast import document_offsets, _Flash
    torch.manual_seed(4911)
    b, t = 3, 1024
    ids = np.ones((b, t), dtype=np.int64)
    ids[:, [4, 20, 33, 99, 231, 234, 512, 513, 881, 1023]] = lab.v11_core.BOS
    ids[1, 0] = lab.v11_core.BOS
    offsets = document_offsets(ids, lab.v11_core.BOS, "cuda")
    kw = dict(device="cuda", requires_grad=True, dtype=torch.bfloat16)
    q, k, v = [torch.randn(b*t, h, 64, **kw) for h in (8, 4, 4)]
    y = _Flash.apply(q, k, v, offsets, t)
    _, mask = lab.v11_core.masks(torch.from_numpy(ids).cuda(), None, None)
    def split(a):
        return a.view(b, t, -1, 64).transpose(1, 2)
    ref = lab.v11_core.tile_attention(split(q), split(k), split(v), False, mask[:,None], True)
    ref = ref.transpose(1, 2).reshape_as(y)
    report = dict(output=compare(y, ref, .01), gradients=compare_grads(y, ref, (q, k, v), .01))
    with torch.no_grad():
        saved = y.view(b,t,8,64)[:, 234:457]
        for x in (q, k, v):
            w = x.view(b,t,-1,64)
            w[:, :234] = -1.
            w[:, 457:] = 1.
        actual = _Flash.apply(q, k, v, offsets, t).view(b,t,8,64)[:, 234:457]
        report["cross_bos_and_future"] = compare(actual, saved, 0)
    return report


def extended():
    results = {}
    torch.manual_seed(716)
    kw = dict(device="cuda", requires_grad=True)
    for k in range(1,5):
        h = torch.randn(3, 128, 512, **kw)
        keys = torch.randn(3, 128, k, 512, **kw)
        route = lab.v11_core.DepthRoute(lab.v11_models.Config()).cuda()
        a, w = fast.native_route(route, h, keys)
        b, wr = route(h, keys)
        results["hip_depth_"+str(k)] = dict(output=compare(a, b), weight=compare(w, wr),
            gradients=compare_grads(a, b, (h, keys, route.query, route.identity_logit), 3.e-5))

    for partial in [True, False]:
        x = torch.randn(3, 128, 8, 64, dtype=torch.bfloat16, **kw)
        co, si = [torch.randn(3, 128, 1, 32, device="cuda") for _ in range(2)]
        a = fast._Rotate.apply(x, co, si, 16 if partial else 32)
        from types import SimpleNamespace
        b = lab.v11_frontier.FrontierBlock.rotate(SimpleNamespace(partial=partial), x, (co, si))
        results[f"rope_partial_{partial}"] = dict(output=compare(a,b,0),gradients=compare_grads(a,b,(x,),0))

    for width in [65, 1024]:
        tokens = torch.randint(0, 20, (3, width), device="cuda")
        tokens[:, [0, 5, 6, 12, 31]] = lab.v11_core.BOS
        _, legal = lab.v11_core.masks(tokens, None, None)
        legal &= (tokens != lab.v11_core.BOS)[:, None, :]
        confirmed = torch.rand(3, width, width, device="cuda") > .65
        confirmed[:, :, 0] = False
        raw = torch.randn(3, width, width, **kw)
        m = lab.v11_core.Witness().cuda()
        out, extra, lift = fast.witness_forward(m, raw, legal, confirmed, None)
        ref, bias, ref_lift = m(raw, legal, confirmed, None)
        a = torch.cat((out, extra[..., None]), -1)
        b = torch.cat((ref, bias[..., None]), -1)
        results["witness_"+str(width)] = dict(output=compare(a, b), lift=compare(lift, ref_lift),
            gradients=compare_grads(a, b, (raw, m.credit, m.trust), .00005))

    for shape in [(8,512,576), (8,576,512), (2,512,2304), (7,64,512)]:
        g = torch.randn(shape,device="cuda")
        g[0].zero_()
        o = lab.v11_optim
        a = fast._polar5(o,o.polar5,g)
        results[f"polar_{shape}"] = compare(a, o.polar5(g), 0)

    hc = lab.v11_frontier.HyperConnection(512).cuda()
    x = torch.randn(3, 128, 2, 512, **kw)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h, ctl = fast.project_hc(hc,x)
        ht, ct = hc(x)
    a = torch.cat((h, *ctl), -1)
    b = torch.cat((ht, *ct), -1)
    results["controls"] = dict(output=compare(a,b,.002), gradients=compare_grads(a,b,(x,hc.proj.weight),.01))
    return results


def bridge_check():
    result = {}
    torch.manual_seed(331)
    kw = dict(device="cuda", requires_grad=True)
    for dtype in (torch.float32,torch.bfloat16):
        for strip in (8,16):
            p, q = (lab.v11_frontier.HyperConnection(512).cuda() for _ in range(2))
            with torch.no_grad():
                for m in (p, q):
                    m.proj.weight.normal_(0, .003)
            x = torch.randn(3, 137, 2, 512, **kw)
            d = torch.randn(3, 137, 512, dtype=dtype, **kw)
            e = torch.randn_like(d, requires_grad=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, c, carry = fast._stage(p, x, strip=strip)
                j, ctrl, mid = fast._stage(q, carry, c, d, strip)
                y = fast._last_write(q, mid, ctrl, e)
                rh, rc = p(x)
                original = p.write(x, rc, d)
                rj, rctrl = q(original)
                ref = q.write(original, rctrl, e)
                actual = torch.cat((h, j, y.flatten(2)), -1)
                expected = torch.cat((rh, rj, ref.flatten(2)), -1)
            result[f"{dtype}_{strip}"] = dict(output=compare(actual, expected, .002),
                gradients=compare_grads(actual, expected, (x,d,e,p.proj.weight,q.proj.weight), .012))
    return result


def grouped_check():
    kw = dict(device="cuda", requires_grad=True)
    torch.manual_seed(618)
    results = {}
    for case, n, experts in (("collapsed", 521, 12), ("partial", 71, 12),
                             ("tiny", 1, 24), ("pool", 1223, 24), ("real", 6144, 12)):
        x = torch.randn(n, 512, **kw)
        up = (torch.randn(experts, 576, 512, device="cuda") * .04).requires_grad_()
        down = (torch.randn(experts, 512, 576, device="cuda") * .04).requires_grad_()
        ids = torch.randn(n, experts, device="cuda").topk(2).indices
        if case == "collapsed":
            ids[:, 0], ids[:, 1] = 3, 7
        slot, order, tiles, ranges, counts, work = fast._moe_plan(ids, experts)
        histogram = torch.bincount(ids.flatten(), minlength=experts)
        assert torch.equal(histogram, counts)
        assert torch.equal(order[slot.long()], torch.arange(2*n, device="cuda"))
        assert torch.equal(slot.argsort(), ids.flatten().argsort(stable=True))
        assert torch.equal(ranges[:, 1].long(), counts)
        assert int(tiles[:, 2].sum()) == n * 2 and int(work) == int(((histogram + 63) // 64).sum()) * 64
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = fast.compact(x, ids, up, down, 256, True)[0]
            y, check, overflow, jobs = fast.grouped(x, ids, up, down)
        assert not bool(overflow) and torch.equal(check, counts) and torch.equal(work, jobs)
        inputs = (x, up, down)
        dy = torch.randn_like(y)
        grads = torch.autograd.grad(y, inputs, dy)
        reference = torch.autograd.grad(ref, inputs, dy)
        again = fast.grouped(x, ids, up, down)[0]
        assert torch.equal(y, again)
        for g, second in zip(grads, torch.autograd.grad(again, inputs, dy), strict=True):
            assert torch.equal(g, second)
        for g in grads[1:]:
            assert not g[histogram == 0].count_nonzero()
        results[case] = dict(output=compare(y, ref, .007),
                             gradients=[compare(g, b, .012) for g, b in zip(grads, reference, strict=True)],
                             assignments=2*n, dropped=0, ordered=True, deterministic=True,
                             occupied_rows=int(work), unused=int((counts == 0).sum()))
    return results


def qkv_check(be):
    torch.manual_seed(744)
    m, opt = be.make("F0", fast.fast_options())
    layer, route = m.layers[1], m.depth["1"]
    kw = dict(device="cuda", requires_grad=True)
    results = {}
    with torch.no_grad():
        layer.qn.weight.uniform_(.6, 1.4)
        layer.kn.weight.uniform_(.6, 1.4)
        route.value_logits.copy_(torch.tensor([-2., 0., 1., 2.], device="cuda"))
    for partial in (True, False):
        layer.partial = partial
        for mix in (False, True):
            z = torch.randn(3, 137, 512, **kw)
            v0 = torch.randn(3, 4, 137, 64, dtype=torch.bfloat16, **kw)
            rope = tuple(torch.randn(3, 137, 1, 32, device="cuda") for _ in range(2))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q, k, v = fast._project_qkv(layer, z, rope, v0 if mix else None, route if mix else None)
                qr = layer.q(z).view(3, 137, 8, 64)
                kr, vr = layer.kv(z).view(3, 137, 2, 4, 64).unbind(2)
                qr = layer.rotate(layer.qn(qr), rope).transpose(1, 2)
                kr = layer.rotate(layer.kn(kr), rope).transpose(1, 2)
                vr = vr.transpose(1, 2)
                if mix:
                    p = route.value_logits.sigmoid().to(vr.dtype).view(1, -1, 1, 1)
                    vr = torch.lerp(vr, v0, p)
            inputs = (z, layer.q.weight, layer.kv.weight, layer.qn.weight, layer.kn.weight)
            if mix:
                inputs += (v0, route.value_logits)
            key = f"partial_{partial}_mix_{mix}"
            results[key] = dict(outputs=[compare(a, b, .003) for a, b in ((q, qr), (k, kr), (v, vr))],
                                gradients=compare_grads(torch.cat((q,k,v), 1), torch.cat((qr,kr,vr), 1),
                                                        inputs, .013))
    # The isolated 137-position test exercises the tail fallback. Check
    # the production tiled weight adjoint separately on a full B6.
    z = torch.randn(6144, 512, **kw)
    q, kv = layer.q.weight, layer.kv.weight
    joined = torch.cat((q.detach(), kv.detach())).bfloat16()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = fast._QKVLinear.apply(z, q, kv, joined, True, 2048)
        ref = torch.cat((layer.q(z), layer.kv(z)), dim=1)
    results["tiled_weight"] = dict(output=compare(out,ref,.001),
                                     gradients=compare_grads(out,ref,(z,q,kv),.006))
    return results


def pass2_components(be):
    """Cover the fused final write, CE tile adjoint and physical optimizer state."""
    import rocm_kernels
    result = {}
    kw = dict(device="cuda", requires_grad=True)
    torch.manual_seed(1815)
    # NaN payloads that would turn into +/- zero with unguarded RNE.
    bits = torch.tensor([0x7fffffff, -1, 0x7fc00000, -8388608, 0x7f800000,
                         0x3f808000, 0x3f818000, -2147483648], dtype=torch.int32, device="cuda")
    a = bits.view(torch.float32).view(1, 1, 8)
    b = fast._scale(a, a.new_ones(1), True)
    assert b[0,0,:3].isnan().all() and torch.equal(b[0,0,3:], a.bfloat16()[0,0,3:])
    result["bf16_nan_payloads"] = 3
    # BOS exactly one, two or three rows from either side of a strip.
    for length in (1, 15, 17, 137):
        ids = torch.randint(0, 100, (2,length), device="cuda")
        for r in (0, 1, 2, 3, 13, 14, 15, 16, 17, 18, 19, 63, 64):
            if r < length:
                ids[:, r] = lab.v11_core.BOS
        rel, _ = lab.v11_core.masks(ids, None, None)
        x = torch.randn(2,length,512, **kw)
        w = torch.randn(4,512, **kw)
        y = fast._WindowCanon.apply(x,w,rel,16)
        ref = fast._Canon.apply(x,w,rel)
        result[f"canon_strip_{length}"] = dict(output=compare(y,ref,0),
            gradients=compare_grads(y,ref,(x,w),0))
    torch.cuda.synchronize()
    for dtype in (torch.float32, torch.bfloat16):
        n = 137
        mid = torch.randn(1,n,2,512, **kw)
        ctrl = torch.rand(4,n, **kw)
        shared = torch.randn(1,n,512,dtype=dtype, **kw)
        p = torch.rand(n,2, **kw)
        val = torch.randn(3*n,512,dtype=torch.bfloat16, **kw)
        slot = torch.randperm(3*n,device="cuda",dtype=torch.int32)[:2*n]
        out, before, sms, rms = fast._HCExit.apply(mid,ctrl,shared,p,val,slot,True)
        routed = 2.*(p[...,None]*val[slot.long()].view(n,2,512).float()).sum(1).view(1,n,512)
        ref = lab.v11_frontier.HyperConnection.write(
            mid,tuple(ctrl[k].view(1,n,1) for k in (0,2,3)),shared.float()+routed)
        a = torch.cat((out.flatten(-2),before),-1)
        b = torch.cat((ref.flatten(-2),lab.v11_frontier.read_streams(ref)),-1)
        result["combine_"+str(dtype)] = dict(output=compare(a,b,0),
            shared=compare(sms,shared.float().square().mean(-1)),
            routed=compare(rms,routed.square().mean(-1)),
            gradients=compare_grads(a,b,(mid,ctrl,shared,p,val),.001))
    torch.cuda.synchronize()
    h = torch.randn(2,137,512, **kw)
    w = (torch.randn(16384,512,device="cuda")*.02).requires_grad_()
    y = torch.randint(0,16384,(2,137),device="cuda")
    y[:,::5] = -100
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a,p,z = fast.hip_ce(h,w,y,113,True,1.e-4)
        b,q,r = fast._legacy_ce(h,w,y,113,True,1.e-4)
    assert not p.requires_grad and not a[:,::5].any() and not z[:,::5].any()
    result["head"] = dict(nll=compare(a,b),peak=compare(p,q),z=compare(z,r),
                          gradients=compare_grads(a+z,b+r,(h,w),.003))
    torch.cuda.synchronize()
    # Directly check the compiled WMMA lane layout against a CPU product.
    lhs, rhs = [torch.randint(-16,17,(16,16),device="cuda").bfloat16() for _ in range(2)]
    out = lhs.new_empty((16,16),dtype=torch.float32)
    rocm_kernels.module().launch("wmma_layout",1,out,lhs,rhs,threads=32)
    result["wmma"] = compare(out.cpu(),lhs.cpu().float()@rhs.cpu().float().T,1.e-6)
    src = torch.randn(3,512,576,device="cuda",dtype=torch.bfloat16)
    dst = src.new_empty((3,512,512))
    fast._launch("polar_syrk",(36,3,1),dst,src,576,threads=128)
    result["syrk"] = compare(dst,torch.bmm(src,src.mT),.001)
    for count, other, split in [(2,576,()), (3,1104,()), (1,512,((4,64,512),(1,256,512)))]:
        shape = (count,other,512) if not split else (512,512)
        p = torch.nn.Parameter(torch.randn(shape,device="cuda")*.02)
        q = torch.nn.Parameter(p.detach().clone())
        base = dict(split=split, momentum=.95, weight_decay=.03, normuon=True, cwd=True, lr=.01)
        # The split reference copies K state back after reshape. Use a
        # multi-layer group as on the trunk, avoiding a single-view self-copy.
        ps = [p, torch.nn.Parameter(p.detach().clone())] if split else [p]
        qs = [q, torch.nn.Parameter(q.detach().clone())] if split else [q]
        opt = lab.v11_optim.Muon([dict(base,params=ps)])
        ref = lab.v11_optim.Muon([dict(base,params=qs)])
        plan = fast._MuonPlan(opt)
        for i in range(2):
            grad = torch.randn_like(p)*.003
            grad[:1].zero_()
            for a0,b0 in zip(ps,qs,strict=True):
                a0.grad = b0.grad = grad
            old_p, old_q = p.detach().clone(), q.detach().clone()
            plan.step()
            torch.cuda.synchronize()
            ref.step()
            torch.cuda.synchronize()
            res = dict(update=compare(p-old_p,q-old_q,.009),
                       momentum=compare(opt.state[p]["momentum_buffer"],ref.state[q]["momentum_buffer"],1.e-6),
                       ema=compare(opt.state[p]["row_ema"],ref.state[q]["row_ema"],.009))
            assert torch.isfinite(p).all()
            if not split:
                assert torch.equal(p[:1],old_p[:1])
            assert opt.state[p]["step"] == ref.state[q]["step"] == i+1
            result[f"mu_{other}_{i}"] = res
    return result


def cast_lifetime(be):
    """Regression test for optimizers that write a leaf without a version bump."""
    from unittest.mock import patch
    opts = fast.fast_options(6)
    model, opt = be.make("F0", opts)
    step, execute = be.setup_step(model, opt, opts, 6)
    schedule, _ = be.schedule()
    old = fast._shadow
    previous = None
    versions = []
    calls = 0
    experts = 0
    count = 0
    w = model.layers[0].hc[0].proj.weight

    def checked(module, weight):
        nonlocal calls, experts
        value = old(module, weight)
        assert torch.equal(value, weight.detach().bfloat16()), "stale HC cast"
        if isinstance(module, str):
            experts += 1
            return value
        if module in seen:
            assert seen[module] == value.data_ptr(), "expected within-step reuse"
        seen[module] = value.data_ptr()
        calls += 1
        return value

    def projected(ctx, z, wq, wkv, joined, split, tile):
        nonlocal count
        assert torch.equal(joined[:512], wq.detach().bfloat16())
        assert torch.equal(joined[512:], wkv.detach().bfloat16())
        count += 1
        return original(ctx, z, wq, wkv, joined, split, tile)

    original = fast._QKVLinear.forward
    with execute, patch.object(fast, "_shadow", checked), patch.object(fast._QKVLinear, "forward", staticmethod(projected)):
        for i in range(5):
            seen = {}
            x, y = schedule.get(i, "cuda")
            before = w.detach().clone()
            step(x, y, be.lab.schedule_factor(i + 1, schedule.steps), schedule.x[i])
            torch.cuda.synchronize()
            assert fast._update_casts.get() is None and len(seen) == 24
            assert not torch.equal(w, before)
            assert torch.equal(old(model.layers[0].hc[0], w), w.detach().bfloat16())
            versions.append(w._version)
            current = w.detach().bfloat16()
            if previous is not None:
                assert not torch.equal(current, previous)
            previous = current
    return dict(steps=5, checked_hc=calls, checked_qkv=count, checked_experts=experts, hc_versions=versions,
                stale_copies=0, within_step_reuse=True, cleared_between_steps=True)


def cpu_arms():
    import mobius_and_t0d2 as ext
    result = lab.verify_zero_leakage(lab.NAMES[:5], torch.device("cpu"))
    for name in (ext.T0, ext.VANILLA, ext.F5, ext.F6):
        result[name] = ext.audit_leakage(ext.build_model(name))
        print(name, result[name]["future_max_abs"], result[name]["cross_bos_max_abs"], flush=True)
        gc.collect()
    for rec in result.values():
        assert rec["future_max_abs"] == rec["cross_bos_max_abs"] == 0.
    return result


def gpu_arms(be, only=None):
    """Check all logits and the live training path with deterministic dropout."""
    import numpy as np
    import mobius_and_t0d2 as ext
    schedule, _ = be.schedule()
    x = schedule.x[0, :2].copy()
    bos = lab.v11_core.BOS
    x[:, [0, 512]] = bos
    rng = np.random.default_rng(411)
    future = x.copy()
    future[:,768:] = rng.integers(bos, size=(2,256))
    future[:,874] = bos
    past = x.copy()
    past[:,1:512] = rng.integers(bos, size=(2,511))
    past[:,218] = bos
    draws = (torch.ones(2,1,1,device="cuda"),torch.ones(2,1024,device="cuda"))
    report = {}

    @torch.no_grad()
    def features(m, data, options, train):
        ids = torch.from_numpy(data.astype(np.int64)).to("cuda")
        m.train(train)
        torch.cuda.synchronize()
        if getattr(m, "vanilla", False):
            with ext.execution(m, options), torch.autocast("cuda",dtype=torch.bfloat16):
                with ext._dense_attention(data, ids.device, train):
                    prepared = ext.v9_core.masks(ids, None, None)
                    h, _ = m.features(ids, prepared=prepared)
                    draft = m.drafts(h, ids, prepared)[0]
                    result = dict(hidden=h, raw_logits=m.head(h), draft_logits=m.head(draft))
            torch.cuda.synchronize()
            return result
        with fast.execution(m, options), torch.autocast("cuda",dtype=torch.bfloat16):
            if train:
                cuts = fast.document_offsets(data, bos, ids.device)
                with fast.packed_attention(lab.v11_core, cuts):
                    h, info = m.features(ids, draws=draws)
            else:
                h, info = m.features(ids)
            logits = m.head(h)
            pointer = info["pointer"]
            result = dict(hidden=h, raw_logits=logits, copy_alpha=pointer["alpha"],
                          pre_gate=pointer["pre_gate"], semantic_slots=torch.stack([
                              row["slots"] for row in info["semantic"].values()], dim=2),
                          expert_ids=torch.stack([row["ids"] for row in info["moe"].values()], dim=2),
                          coefficients=torch.stack([row.get("signed_weights",row["probs"])
                                                     for row in info["moe"].values()], dim=2))
            torch.cuda.synchronize()
            return result

    def same(a,b,region):
        d = {}
        for k,v in a.items():
            first, second = v[:,region], b[k][:,region]
            d[k] = float((first.float()-second.float()).abs().max())
        return d

    arms = {f"F{i}": name for i, name in enumerate(lab.NAMES[:5])}
    arms.update(T0=ext.T0, T0ref=ext.VANILLA, F5=ext.F5, F6=ext.F6)
    for code, name in arms.items():
        if only is not None and code not in only:
            continue
        torch.cuda.empty_cache()
        ref = fast.reference_options()
        opts = fast.fast_options()
        model,opt = be.make(code, ref)
        baseline = features(model, x, ref, False)
        if code in ("T0", "T0ref", "F5", "F6"):
            opts = ext.configure(model, opts)
        else:
            opts = fast.for_model(model, opts)
            fast.configure(model, opts)
        evaluated = features(model, x, opts, False)
        item = {"eval_against_rms":same(baseline,evaluated,slice(None))}
        del baseline,evaluated
        live = features(model, x, opts, True)
        for label, change, region in (("future",future,slice(0,768)),("cross_bos",past,slice(512,None))):
            other = features(model, change, opts, True)
            assert not torch.equal(live["raw_logits"], other["raw_logits"])
            item["training_" + label] = same(live, other, region)
            del other
        assert all(v == 0. for rec in item.values() for v in rec.values()), (name, item)
        print(name,item,flush=True)
        report[name] = item
        del model, opt, live
        gc.collect()
    return report


def training_parity(reference, test, exact):
    """Compare corresponding updates on one fixed, real twenty-step prefix."""
    import math
    assert reference["model"] == test["model"] and reference["micro_batch"] == test["micro_batch"]
    a,b = reference["metrics"],test["metrics"]
    assert len(a) == len(b) == 20
    assert test["parameters_finite"] and test["optimizer_state_finite"]
    assert all(r.get("dead_experts",0)==0 for r in b)
    def ulp(x):
        return 2.**(math.frexp(abs(x))[1]-8)
    delta = [abs(t["loss"]-r["loss"]) for t,r in zip(b,a,strict=True)]
    grad = [abs(t["grad_norm_before_clip"]-r["grad_norm_before_clip"]) for t,r in zip(b,a,strict=True)]
    result = dict(initial_loss_delta=delta[0], final_loss_delta=delta[-1], max_loss_delta=max(delta),
                  mean_abs_loss_delta=sum(delta)/len(delta), loss_deltas=delta,
                  end_within_1em3=delta[-1] <= 1.e-3, every_step_within_1em3=max(delta) <= 1.e-3,
                  initial_grad_delta=grad[0], final_grad_delta=grad[-1], max_grad_delta=max(grad),
                  first_loss_ulp_bf16=ulp(a[0]["loss"]), last_loss_ulp_bf16=ulp(a[-1]["loss"]),
                  all_step_records_equal=a==b, model_state_equal=reference["state_sha256"]==test["state_sha256"],
                  optimizer_state_equal=reference["optimizer_sha256"]==test["optimizer_sha256"])
    if exact:
        assert result["all_step_records_equal"] and result["model_state_equal"] and result["optimizer_state_equal"], result
    else:
        assert delta[0] < result["first_loss_ulp_bf16"] and delta[-1] < result["last_loss_ulp_bf16"], result
        assert grad[0] / a[0]["grad_norm_before_clip"] < .01, result
        if test["model"] in ("F0", "M0", "T0"):
            assert delta[-1] <= 1.e-3, result
    return result


def compare_arms(be):
    s, generation = be.schedule()
    report = dict(generation=generation, schedule_sha256=s.sha256, checks={})
    for name in ("F0","F1","F2","F3","F4","M0","T0"):
        checks = report["checks"][name] = {}
        for key in ("eager", "strict", "fast"):
            row = be.run(s, name, key, be.options_for(key), 6, 20, 4, audit=True)
            checks[key] = row
            if key != "eager":
                checks[key+"_comparison"] = training_parity(checks["eager"], row, key=="strict")
    return report


def static_bounds():
    """CPU audit of every lane map and all four requested row counts."""
    import math
    from rocm_kernels import ABI
    shapes = {}
    # WMMA register fragments must cover each 64x64 tile exactly once.
    outputs = [((t//64)*32+(t%32)//16+16*i+2*k, (t//32%2)*32+t%16+16*j)
               for t in range(128) for i in range(2) for j in range(2) for k in range(8)]
    assert len(set(outputs)) == len(outputs) == 4096
    assert min(min(x) for x in outputs) == 0 and max(max(x) for x in outputs) == 63
    # Inverse of the pair-swizzled LDS store. Each lane stores 8 two-byte
    # pairs in its row group. All 64x32 elements must have one writer.
    positions = set()
    for t in range(128):
        for j in range(8):
            row = (t % 8) * 8 + j
            col = (t // 8) ^ ((t & 3)*4)
            assert col < 16 and (row * 20 + col) * 4 + 4 <= 64 * 40 * 2
            assert ((col // 4) ^ (row//8 & 3)) == (t//8)//4
            positions.add((row, col))
    assert len(positions) == 64 * 16
    for b in (6, 12):
        for t in (64, 1024):
            rows = b*t
            record = {}
            for experts in (12, 24):
                n = 2*rows
                capacity = (n+63*min(n, experts))//64
                # Highest possible sum ceil(count/64) at fixed total n.
                assert capacity == min(n, experts) + (n-min(n, experts))//64
                assert (capacity*64*576) < 2**31
                assert (n+255)//256*experts < 2**31
                record[str(experts)] = dict(assignments=n, tile_capacity=capacity,
                                            padded_capacity=capacity*64, count_blocks=(n+255)//256)
            assert rows % 8 == 0 and rows <= 65535
            # qkv_post, three wave groups, four heads each, plus V on group 2.
            assert (rows-1)*1024 + 2*256 + 3*64 + 31 + 256 + 32 == rows*1024-1
            assert (2*rows+rows-1)*64 + 63 == 3*rows*64-1
            assert (rows-1)*512+255+256 == rows*512-1  # F2 residual index
            for strip in (4, 8, 12, 16, 24, 32, 64):
                for start in range(0, rows, strip):
                    end = min(rows, start+strip)
                    assert 0 <= start < end <= rows and start//strip < math.ceil(rows/strip)
                    # Only clamped loads in the three-row Canon halo.
                    assert max(0, start-3) >= 0 and min(rows-1, end+2) < rows
            record.update(rows=rows, qkv_grid=[rows//8, 3], hc_grid=math.ceil(rows/16),
                          canon_grid=math.ceil(rows/16), qkv_last_element=rows*1024-1,
                          vocab_last_element=rows*16384-1)
            assert record["vocab_last_element"] < 2**31
            shapes[f"B{b}T{t}"] = record
    return dict(shapes=shapes, tile_outputs=len(outputs), transposed_pairs=len(positions),
                wmma_lds_bytes=4*64*40*2, signatures=len(ABI))


class LaunchGuard:
    """One completely drained launch at a time. Never use these times as throughput."""

    def __init__(self):
        self.report = {}
        self.max_wait = 0.
        self.last = "initialization"

    def barrier(self, name):
        start = time.perf_counter()
        torch.cuda.synchronize()
        delay = time.perf_counter() - start
        self.max_wait = max(self.max_wait, delay)
        self.last = name
        if delay > 2.:
            raise TimeoutError(f"{name} took {delay:.3f}s. Stop qualification.")
        return delay

    def before(self, name, grid, threads, args):
        self.barrier("upstream of " + name)
        x, y, z = grid
        for a in args:
            if torch.is_tensor(a):
                assert a.is_cuda and a.device.index == 0 and a.data_ptr() and a.numel(), (name, a.shape)
                assert a.is_contiguous(), (name, a.shape, a.stride())
                offset = a.storage_offset() * a.element_size()
                assert offset + a.nbytes <= a.untyped_storage().nbytes()
        if name == "moe_count":
            rank, prefix, ids, n, k = args
            assert n == rank.numel() == ids.numel() and 0 < k <= 24 and prefix.shape == (x, k)
            assert ids.dtype == torch.long and x == (n+255)//256
            assert int(ids.min()) >= 0 and int(ids.max()) < k
        elif name == "moe_scan":
            prefix, tiles, ranges, counts, work, blocks, k, cap = args
            assert prefix.shape == (blocks,k) and tiles.shape == (cap, 4)
            assert ranges.shape == (k, 2) and len(counts) == k and work.numel() == 1
        elif name == "moe_place":
            slot, order, ids, rank, prefix, ranges, n, e = args
            counts = torch.bincount(ids.flatten().cpu(), minlength=e)
            assert torch.equal(ranges[:,1].cpu().long(), counts)
            assert int(((counts + 63)//64).sum())*64 <= len(order)
        elif name == "moe_pack8":
            out, data, order, tiles = args
            assert out.shape == (len(tiles)*64,512) and len(order) == x*4 == len(out)
            assert data.size(1) == 512 and out.dtype == torch.bfloat16 and data.dtype == torch.float32
        elif name in ("moe_up", "moe_down", "moe_dup", "moe_ddown"):
            dst, lhs, rhs, tiles, pre = args
            assert len(dst) == len(lhs) == len(tiles)*64 == x*64 and dst.size(1) == y*64
            assert (rhs.shape[-2:] == ((dst.size(1),lhs.size(1)) if name in ("moe_up","moe_down")
                                        else (lhs.size(1),dst.size(1))))
            assert all(u.dtype == torch.bfloat16 and u.data_ptr() % 16 == 0 for u in (dst,lhs,rhs,pre))
            if name == "moe_ddown":
                assert pre.shape == dst.shape
        elif name in ("moe_wup", "moe_wdown"):
            dst, g, a, ranges = args
            assert dst.shape == (z, y*64, x*64) and len(g) == len(a) and len(ranges) == z
            assert dst.dtype == torch.float32 and g.dtype == a.dtype == torch.bfloat16
            assert g.shape[1] == y*64 and a.shape[1] == x*64
            assert all(0 <= start <= start + ((length+31)//32)*32 <= len(a)
                       for start, length in ranges.cpu().tolist())
        elif name == "moe_merge":
            dst, g, slot, n = args
            assert dst.shape == (n,512) and len(slot) == 2*n and x == (n+3)//4
            assert 0 <= int(slot.min()) <= int(slot.max()) < len(g)
        elif name.startswith("qkv_"):
            n = args[-1]
            if name == "qkv_post":
                assert [v.numel() for v in args[:5]] == [n*512, n*256, n*256, n*12, n*1024]
                assert x == (n+7)//8 and y == 3 and args[4].dtype == torch.bfloat16
                assert args[7].numel() == args[8].numel() == 32*n
            elif name == "qkv_backward":
                assert x == (n+7)//8 and y == 3
                assert args[0].numel() == n*1024 and args[1].numel() == 3*n*64
                assert [v.numel() for v in args[4:9]] == [n*512,n*256,n*256,n*1024,n*12]
                if args[-3]:
                    assert args[2].numel() == n*256 and args[3].numel() == n*4
            else:
                assert x == 128+4*args[-2] and args[3].numel() == n*192
        elif name.startswith(("hc_start2","hc_middle2")):
            grad = name.endswith("_grad")
            n, strip = args[14:16] if grad else args[9:11]
            assert x == (n+strip-1)//strip
            if grad:
                assert [v.numel() for v in args[4:11]] == [512*n,4*n,1024*n,1024*n,4096,4*n,n]
                assert args[0].numel() == 1024*n and args[1].shape == (x,4096)
            else:
                assert [v.numel() for v in args[:6]] == [512*n,4*n,n,1024*n,1024*n,4096]
        elif name.startswith(("hc_exit","hc_combine")):
            grad = name.endswith("_grad")
            assert args[0].numel() == 1024*x and args[0].dtype == torch.float32
            assert args[7 if grad else 4].numel() == 1024*x
            if name.startswith("hc_combine"):
                prob, val, slot = args[10:13] if grad else args[7:10]
                assert prob.numel() == len(slot) == 2*x and val.dtype == torch.bfloat16
                assert int(slot.min()) >= 0 and int(slot.max()) < len(val)
        elif name.startswith("canon_window"):
            n, d4, strip = args[-3:]
            assert d4 == 128*x and y == (n+strip-1)//strip
            assert args[0].numel() == n*d4*4 and args[0].dtype == torch.float32
            assert args[-4].dtype == torch.long and args[-4].numel() == n
            if name.endswith("_grad"):
                assert args[1].numel() == 4*y*d4*4
        elif name == "polar_syrk":
            out, src, k = args
            assert x == 36 and src.shape == (y,512,k) and out.shape == (y,512,512) and k % 32 == 0
        elif name == "mu_momentum":
            part, table = args
            assert table.shape == (y,64) and part.shape == (y,x)
        elif name.startswith("vocab_"):
            assert x > 0 and y == (8 if "grad" in name else 1)
            assert args[1 if "grad" in name else 4].numel() == x*16384
        self.start = time.perf_counter()

    def after(self, name, grid, threads, args):
        self.barrier(name)
        elapsed = time.perf_counter()-self.start
        if elapsed > 2.:
            raise TimeoutError(f"Slow kernel {name} {elapsed:.3f}s")
        if name == "moe_scan":
            _, tiles, ranges, counts, work, _, e, cap = args
            v = tiles.cpu()
            assert (v[:,2] >= 0).all() and (v[:,2] <= 64).all()
            assert torch.equal(v[:,1], torch.arange(cap)*64)
            assert (v[v[:,2] > 0,0] < e).all() and (v[:,0] >= 0).all()
            assert int(v[:,2].sum()) == int(counts.sum()) and int(work) <= cap*64
        elif name == "moe_place":
            slot, order, ids = args[:3]
            s = slot.cpu().long()
            assert int(s.min()) >= 0 and int(s.max()) < len(order)
            assert torch.equal(order.cpu()[s].long(), torch.arange(len(s)))
            assert torch.equal(s.argsort(), ids.flatten().cpu().argsort(stable=True))
        rec = self.report.setdefault(name, dict(calls=0, max_ms=0., max_grid=list(grid), threads=threads))
        rec["calls"] += 1
        rec["max_ms"] = max(rec["max_ms"], elapsed * 1000)
        rec["max_grid"] = [max(i, j) for i, j in zip(rec["max_grid"], grid, strict=True)]


def guarded_step(be, name, b, t, options=None):
    """Single real microbatch, one optimizer update, native dispatch fences."""
    import math
    import rocm_kernels
    if (b,t) not in ((1,128), (6,1024), (12,1024)):
        raise ValueError("use the small, B6 or B12 qualification shape")
    o = options or be.options_for("fast", b)
    schedule, _ = be.schedule()
    x, y = schedule.get(0, "cuda")
    x, y = x[:b,:t].contiguous(), y[:b,:t].contiguous()
    h = schedule.x[0,:b,:t].copy()
    m, opt = be.make(name, o)
    if getattr(m, "vanilla", False):
        import mobius_and_t0d2 as ext
        step = ext.make_step(m, opt, b, 1, m._bench_options)
        run = ext.execution(m, m._bench_options)
    else:
        o = getattr(m, "_bench_options", fast.for_model(m, o))
        step, run = fast.Step(m, opt, b, 1, o), fast.execution(m, o)
    lib, guard = rocm_kernels.module(), LaunchGuard()
    torch.cuda.synchronize()
    lib.guard = guard
    try:
        with run:
            loss, norm = step(x, y, be.lab.schedule_factor(1, schedule.steps), h)
            guard.barrier("optimizer tail")
        assert math.isfinite(float(loss)) and math.isfinite(float(norm))
        assert all(torch.isfinite(p).all().item() for p in m.parameters())
        assert all(p.grad is None or torch.isfinite(p.grad).all().item() for p in m.parameters())
        valid = int(((y >= 0) & (y != be.lab.v11_core.BOS)).sum())
        assert all(int(v.sum()) == 2*valid for v in step.last_counts.values())
        import hashlib

        def checksum(x):
            return hashlib.sha256(x.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()).hexdigest()

        digests = {key: [checksum(p), checksum(p.grad) if p.grad is not None else None]
                   for key, p in m.named_parameters()}
        return dict(model=name, batch=b, sequence=t, loss=float(loss), grad_norm=float(norm),
                    digests=digests,
                    finite=True, dropped=0, max_wait_ms=guard.max_wait*1000,
                    kernels=guard.report, calls=sum(r["calls"] for r in guard.report.values()))
    finally:
        lib.guard = None


def guarded_dispatch(be, name, b):
    """Fence ATen as well as native launches. Time only the GPU wait here."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Fence(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.times = {}
            self.count = 0

        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            result = op(*args, **(kwargs or {}))
            start = time.perf_counter()
            torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - start)
            self.count += 1
            self.times[str(op)] = max(self.times.get(str(op), 0.), ms)
            if ms > 2000:
                raise TimeoutError(f"{op}: isolated wait {ms:.2f} ms")
            return result

    with Fence() as fence:
        report = guarded_step(be, name, b, 128 if b == 1 else 1024)
    report.update(aten_calls=fence.count,
                  aten_max_ms=sorted(fence.times.items(), key=lambda item: -item[1])[:10])
    return report


def runner_smoke(be, code):
    """Real five-batch CLI engine with reduced eval sets and in-memory serialization."""
    import io
    import math
    from types import SimpleNamespace
    from unittest.mock import patch
    import run_mobius_t0d2 as runner

    argv = ["--run-rocm", "--mib", "256", "--models", "F0", "T0", "T0ref", "--micro-b", "12",
            "--accum", "1", "--fast-rocm", "--benchmarks", "--save-weights", "--bench-bs", "2"]
    args = runner.arguments(argv)
    assert args.models == [runner.F0, runner.T0, runner.VANILLA] and args.benchmarks and args.save_weights
    off = runner.arguments(["--no-benchmarks", "--no-save-weights"])
    assert not off.benchmarks and not off.save_weights
    name = dict(zip(("F0","T0","T0ref"), args.models, strict=True))[code]
    data = runner.load_data(args)
    opts = fast.select_options(args.fast_rocm, args.micro_b)
    full = data["schedule"]
    data["schedule"] = SimpleNamespace(steps=5, x=full.x[:5], valid=full.valid[:5],
        tokens=int(full.valid[:5].sum()), sha256=full.sha256, get=full.get)
    data["val"] = {key: [next(d[:1024] for d in docs if len(d) >= 512)] for key, docs in data["val"].items()}
    data["byte_counts"] = {k: [int(data["lengths"][d].sum()) for d in docs] for k, docs in data["val"].items()}
    data["probe"] = runner.arena.build_val_probe(data["val"], data["table"], max_windows_per_dom=1)
    data["bench"] = {k: v[:2] for k, v in data["bench"].items()}
    weights, records = {}, []

    class Buffer(io.BytesIO):
        def replace(self, path):
            self.seek(0)
            state = torch.load(self, map_location="cpu", weights_only=True)
            floats = [w for w in state.values() if w.is_floating_point()]
            assert floats and all(t.dtype == torch.bfloat16 and torch.isfinite(t).all() for t in floats)
            weights.update(serialized_bytes=self.getbuffer().nbytes, tensors=len(state),
                           bf16_tensors=len(floats), reloaded=True)
            self.close()

    class MemoryPath:
        def __init__(self, name):
            self.name = name

        def __truediv__(self, key):
            return MemoryPath(key)

        @property
        def parent(self):
            return self

        def mkdir(self, *args, **kwargs):
            pass

        def with_name(self, name):
            return Buffer()

        def __str__(self):
            return "memory/" + self.name

    original = runner.M.make_step

    class Timed:
        def __init__(self, step):
            self.step = step

        @property
        def last_counts(self):
            return self.step.last_counts

        def __call__(self, *values, **kwargs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = self.step(*values, **kwargs)
            torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - start)
            if ms >= 500:
                raise TimeoutError(f"{name} B12 step {ms:.2f} ms")
            loss, norm = map(float, result)
            assert math.isfinite(loss + norm)
            records.append(dict(ms=ms, loss=loss, norm=norm))
            return result

    def timed(model, opt, b, accum, options):
        if b != 12:
            return original(model, opt, b, accum, options)
        with torch.random.fork_rng(devices=[0]):
            be._prime_runtime(full, code, "fast")
            gc.collect()
        return Timed(original(model, opt, b, accum, options))

    with patch.object(runner.M, "make_step", timed):
        result = runner.train_one(name, args, data, opts, dict(smoke=True), out=MemoryPath("smoke"))
    assert len(records) == 5 and len({r["loss"] for r in records}) == 5
    assert set(result["benchmarks"]) == {"arc", "hella", "piqa", "lambada", "human", "mbpp"}
    assert all(r["n"] == 2 for r in result["benchmarks"].values()) and weights["reloaded"]
    return dict(model=name, flags=argv, cache=data["info"], prefix_steps=5, validation_docs=4,
                benchmark_records_each=2, benchmark_results=result["benchmarks"], weights_in_memory=weights,
                steps=records, peak_allocated_gib=result["train"]["peak_alloc_gib"],
                peak_reserved_gib=result["train"]["peak_resv_gib"], cpu_leakage=result["leakage_cpu"])


def main():
    global torch, F, lab, fast
    import bench_rocm as be
    if "--cpu" in sys.argv:
        # Provides optional tokenizer dependencies in the CPU-only venv.
        import mobius_and_t0d2
    be.imports()
    torch, lab, fast = be.torch, be.lab, be.fast
    F = torch.nn.functional
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=be.WORK/"kernels.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpu", action="store_true")
    group.add_argument("--guard", type=int, choices=(1, 6, 12))
    group.add_argument("--runner-smoke", action="store_true")
    parser.add_argument("--model", default="F0")
    group.add_argument("--gpu-arms", action="store_true")
    group.add_argument("--twenty-steps", action="store_true")
    args = parser.parse_args()
    if not args.cpu:
        props = torch.cuda.get_device_properties(0)
        if "gfx1100" not in props.gcnArchName or not torch.version.hip:
            raise RuntimeError("expected the local gfx1100 ROCm stack")
        torch.cuda.set_per_process_memory_fraction(13.5 * be.GIB / props.total_memory)
    if args.guard:
        out = guarded_dispatch(be, args.model, args.guard)
    elif args.runner_smoke:
        out = runner_smoke(be, args.model)
    elif args.cpu:
        out = cpu_arms()
    elif args.gpu_arms:
        out = gpu_arms(be)
        be.dump(args.out,out)
        assert all(not value for item in out.values() for case in item.values() for value in case.values())
    elif args.twenty_steps:
        out = compare_arms(be)
    else:
        out = components()
        out["flash"] = flash_check()
        out.update(extended())
        out["bounds"] = static_bounds()
        out["pass2"] = pass2_components(be)
        out["cast_lifetime"] = cast_lifetime(be)
        out["bridge"] = bridge_check()
        out["grouped"] = grouped_check()
        out["qkv"] = qkv_check(be)
        print("Component checks passed", flush=True)
    be.dump(args.out, out)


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
