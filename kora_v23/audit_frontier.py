"""Independent algebra, memory, folding and optimizer tests for the seven arms."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import pilot_v9_kora_v23 as pilot
from audit_models import DEVICE, TOL, error, fingerprint, sample, seeded_model
from v9_contract import NAMES
from v9_core import BOS, MTP, Block, ContextStatic, CopyDoc, Static, V, masks
from v9_frontier import (
    CanonConv,
    FoldedNorm,
    FrontierBlock,
    HyperConnection,
    ValueRoute,
)
from v9_optim import HIDDEN, Muon, cautious_source, normalize_rows, partition, polar5
from v9_sink import (
    dense_sink,
    explicit_oracle,
    flex_lse_api,
    lse_adapter,
    sink_preflight,
)


@torch.no_grad()
def design_checks(m):
    """Count real tensors and compare every branch to direct functional operations."""
    assert m.c.context == 1024 and (m.c.d, m.c.layers, m.c.heads, m.c.kv, m.c.head) == (
        512,
        12,
        8,
        4,
        64,
    )
    assert m.c.theta == 50000 and m.k == 1 and m.c.mtp_weight == 0.30
    assert tuple(m.emb.weight.shape) == (16385, 512) and BOS == V == 16384
    assert all(p.requires_grad for p in m.parameters())
    assert sum(p.numel() for p in m.parameters()) == 60_310_672
    assert type(m.mtp) is MTP and type(m.mtp.block) is Block
    assert m.mtp.block.c.ff == 1536 and sum(p.numel() for p in m.mtp.parameters()) == 3_672_704
    assert m.mtp.block.sink is None
    assert not any("output_gate" in key for key, _ in m.named_parameters())
    ids = torch.tensor([[BOS, 12, 57, 57, 12, 91, 23, BOS, 383]])
    z = torch.randn(1, 9, 512)
    assert torch.equal(m.head(z), F.linear(z, m.emb.weight[:-1]))
    widths = []
    peak = 0.0
    for i, block in enumerate(m.layers):
        assert block.q.weight.shape == (512, 512) and block.kv.weight.shape == (512, 512)
        assert block.qn.weight.shape == block.kn.weight.shape == (64,)
        expect = 2112 if i < 11 else 2027
        if not m.vanilla:
            expect = 2256 if i in (8, 9, 11) else 2304
            assert type(block) is FrontierBlock and len(block.hc) == len(block.canon) == 2
            assert all(type(u) is HyperConnection for u in block.hc)
            assert all(type(u) is CanonConv for u in block.canon)
            assert isinstance(block.pre, FoldedNorm)
            assert block.pre.folded == (4 if i else 0) + (2 if i < 6 else 0) + 8 * int(m.has_sink)
            assert block.partial == (m.variant == "C2")
            if m.has_sink:
                assert block.sink.shape == (8,) and block.sink.dtype == torch.float32
                assert not block.sink.count_nonzero()
            else:
                assert block.sink is None
            expected = F.linear(F.linear(z, block.up.weight).clamp_min(0.0).square(), block.down.weight)
        else:
            assert type(block) is Block and block.sink is None
            assert getattr(block.post, "folded", 0) == 496 * int(i == 11)
            u, v = F.linear(z, block.up.weight).chunk(2, -1)
            expected = F.linear(F.silu(u) * v, block.down.weight)
        assert block.down.in_features == block.c.ff == expect
        assert block.up.out_features == expect * (2 if m.vanilla else 1)
        widths.append(expect)
        peak = max(peak, error(expected, block.mlp(z)))
    assert peak <= TOL
    m.eval()
    if m.vanilla:
        assert m.anchor == m.c.base_anchor == 0.0 and not m.mhc and not m.unet
        assert not m.semantic and not m.depth and m.skip_gates is None
        assert not any(
            isinstance(x, (CopyDoc, Static, ValueRoute, HyperConnection, CanonConv))
            for x in m.modules()
        )
        assert not any(hasattr(m, key) for key in ("bank", "pointer", "memory"))
        c = m.make_cache()
        assert c.copy_kv is c.conv is c.streams is None
        assert sum(widths) == 25_259
    else:
        assert m.anchor == 0.08 and m.streams == 2 and m.sem_mode == "xor"
        assert m.c.static_layers == (1, 10) and m.c.readers == (3, 6, 9)
        assert len(m.depth) == 11 and len(m.skip_gates) == 6 and m.bank.u.shape == (4, 64, 16)
        assert m.pointer.guard and m.pointer.witness is not None
        assert type(m.memory) is (ContextStatic if m.variant == "C3" else Static)
        assert sum(widths) == 27504
        # The load report may permute entire (ID, weight) pairs only.
        site = m.semantic["3"].train()
        detail = {}
        normed, indices, probs = site.route(z, m.bank)
        value = m.bank.values(indices + site.offset)
        pooled = site.read((value * probs[..., None]).sum(-2).flatten(-2))
        ref = z + site.gate(torch.cat((normed, pooled), -1)).sigmoid() * site.out(pooled)
        actual = site(z, detail, m.bank)
        ordered, permutation = indices.sort(-1)
        assert torch.equal(actual, ref)
        assert torch.equal(ordered, detail["slots"])
        assert torch.equal(probs.gather(-1, permutation), detail["probs"])
        site.eval()
    labels = (ids + 1) % V
    loss, info = m(ids, labels)
    main, base, draft = info["loss_parts"]
    assert error(loss, main + m.anchor * base + 0.3 * draft) < 1e-6
    if m.vanilla:
        assert torch.equal(main, base) and info["pointer"] is None
    adam, muon = partition(m)
    trunk = {id(p) for g in muon for p in g["params"]}
    assert len(trunk) == 60
    assert trunk == {id(p) for key, p in m.named_parameters() if HIDDEN.fullmatch(key)}
    assert all(
        g["normuon"] == (m.variant in ("C4", "C5")) and g["cwd"] == (m.variant == "C5") for g in muon
    )
    if m.has_sink:
        nodecay = {id(p) for g in adam if g["weight_decay"] == 0.0 for p in g["params"]}
        assert all(id(b.sink) in nodecay for b in m.layers)
    return dict(
        widths=widths,
        equation_max=peak,
        tied_head=True,
        anchor=m.anchor,
        main_params=sum(p.numel() for p in m.parameters()) - 3_672_704,
        draft_sha=fingerprint(m.mtp),
        embedding_sha=fingerprint(m.emb),
        state_sha=fingerprint(m),
        muon_matrices=len(trunk),
    )


@torch.no_grad()
def mirror_checks(m):
    """Recover the skip from stream differences and reconstruct every cached V."""
    m.eval()
    inputs, outputs, values, hooks = [], [], [], []

    def block_hook(module, args, result):
        inputs.append(args[0].clone())
        outputs.append(result[0].clone())

    def kv_hook(module, args, result):
        values.append(result[..., 256:].reshape(1, -1, 4, 64).transpose(1, 2).clone())

    try:
        for block in m.layers:
            hooks.append(block.register_forward_hook(block_hook))
            hooks.append(block.kv.register_forward_hook(kv_hook))
        x, _ = sample(1, 37)
        cache = m.make_cache()
        # Suppress the optional canonical address replay for hook counting only.
        with patch("v9_models.PrefixRouting", return_value=None):
            m.features(x, cache=cache)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(inputs) == len(outputs) == len(values) == 12
    skip, value, variation = 0.0, 0.0, []
    for i in range(6, 12):
        j = 11 - i
        ref = outputs[i - 1] + outputs[j] * m.skip_gates[j].reshape(1, 1, 2, 1)
        # Corrections after the skip are the same in both streams.
        skip = max(skip, error(inputs[i][:, :, 0] - inputs[i][:, :, 1], ref[:, :, 0] - ref[:, :, 1]))
        assert not torch.equal(ref, outputs[i - 1])
    for i, v in enumerate(values):
        expected = v
        if i:
            r = m.depth[str(i)]
            z = ((v.double() - values[0].double()).mean(-1, keepdim=True) * 8.0).tanh()
            alpha = (r.value_logits.view(1, 4, 1, 1) + r.value_slope.view(1, 4, 1, 1) * z).sigmoid()
            variation.extend((alpha.amax(2) - alpha.amin(2)).flatten().tolist())
            expected = (1.0 - alpha) * v + alpha * values[0]
        value = max(
            value, error(cache.kv[i, 1].double(), F.pad(expected.double(), (0, 0, 0, 1024 - v.size(2))))
        )
    assert max(skip, value) < TOL and min(variation) > 0.0
    return dict(mirrors=6, skip_max=skip, value_max=value, varying_head_gates=len(variation))


def fold_checks():
    """Non-unit gains commute with all four taps and both halves of a SwiGLU projection."""
    torch.manual_seed(131)
    x = torch.randn(2, 31, 512)
    rel = torch.arange(31).expand(2, -1) % 7
    gain = torch.randn(512)
    errors = []
    for n in (2, 4, 6, 10, 12, 14, 496):
        folded = FoldedNorm(512, n)
        scale = torch.ones_like(gain)
        scale[-n:] = gain[-n:]
        with torch.no_grad():
            folded.weight.copy_(gain[:-n])
            ref = F.rms_norm(x, (512,), gain, eps=1e-5)
            if n == 496:
                w = torch.randn(4054, 512) * 0.02
                errors.append(error(F.linear(ref, w), F.linear(folded(x), w * scale)))
            else:
                a, b = CanonConv(512), CanonConv(512)
                a.weight.normal_(std=0.2)
                b.weight.copy_(a.weight * scale)
                errors.append(error(a(ref, rel), b(folded(x), rel)))
    assert max(errors) < TOL
    # Compare the paired shadow with its 96 sinks disabled. No extra gains can leak in.
    c0, c1 = seeded_model("C0").eval(), seeded_model("C1").eval()
    with torch.no_grad():
        for b in c1.layers:
            b.sink = None
        x, _ = sample(1, 43)
        shadow = error(c0(x)[0], c1(x)[0])
    assert shadow == 0.0
    return dict(max_abs=max(errors), tail_sizes=[2, 4, 6, 10, 12, 14, 496], folded_only_shadow=shadow)


def rope_check():
    """Compare Q and K to independent complex multiplication on the original grid."""
    m = seeded_model("C2")
    ids, _ = sample(2, 137)
    rel, _ = masks(ids, None, None)
    table = tuple(t[rel].unsqueeze(-2) for t in m.rope.unbind())
    theta = rel.double()[..., None, None] * 50000.0 ** (-torch.arange(32, dtype=torch.float64) / 32.0)
    errors, gradients, norms = [], [], []
    for heads in (8, 4):
        x = torch.randn(2, 137, heads, 64, requires_grad=True)
        a, b = x.double().chunk(2, -1)
        full = torch.complex(a, b) * torch.polar(torch.ones_like(theta), theta)
        ref = torch.cat((full.real[..., :16], a[..., 16:], full.imag[..., :16], b[..., 16:]), -1)
        upstream = torch.randn_like(x)
        expected = torch.autograd.grad(ref, x, upstream.double(), retain_graph=True)[0]
        for layer in m.layers:
            got = layer.rotate(x, table)
            errors.append(error(got.double(), ref))
            gradients.append(error(torch.autograd.grad(got, x, upstream)[0], expected))
            assert torch.equal(got[..., 16:32], x[..., 16:32]) and torch.equal(
                got[..., 48:], x[..., 48:]
            )
        norms.append(error(got.double().norm(dim=-1), x.double().norm(dim=-1)))
        assert torch.equal(got[ids == BOS], x[ids == BOS])
        draft = m.mtp.block.rotate(x, table)
        assert not torch.equal(draft[..., 16:32], got[..., 16:32])
        errors.append(error(draft.double(), torch.cat((full.real, full.imag), -1)))
    assert max(errors + gradients + norms) <= TOL, (max(errors), max(gradients), max(norms))
    return dict(
        pairs=16,
        original_frequencies=True,
        unchanged_exact=True,
        full_draft=True,
        output_max=max(errors),
        gradient_max=max(gradients),
        norm_drift=max(norms),
    )


def context_check():
    """Check both injection sites against a direct normalized product and a dropped row."""
    m = seeded_model("C3")
    ref = seeded_model("C0").memory
    module = m.memory
    maxima, bf16, flops = [], [], []
    for i, gate in enumerate(module.gates):
        assert (gate.weight[:, :512] == 1.0).all() and gate.bias.item() == -2.0
        assert torch.equal(gate.weight[:, 512:], ref.gates[i].weight[:, 512:])
        assert torch.equal(module.out[i].weight, ref.out[i].weight)
        h = torch.randn(2, 19, 512, requires_grad=True)
        e = torch.randn(2, 19, 128) * 0.02
        e[0] = 0.0
        e.requires_grad_()
        upstream = torch.randn_like(h) * 0.05
        variables = (h, e, module.out[i].weight, gate.weight, gate.bias)

        def rms(z):
            return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5)

        v = e @ module.out[i].weight.T
        match = rms(h) * rms(v) / 512.0**0.5
        logit = torch.cat((match, e), -1) @ gate.weight.T + gate.bias
        expected = h + torch.sigmoid(logit) * v
        grad = torch.autograd.grad(expected, variables, upstream)
        with FlopCounterMode(display=False) as counter:
            got = module.inject(h, e, i)
        flops.append(counter.get_total_flops() // (2 * 19))
        assert torch.equal(got[0], h[0])
        actual = torch.autograd.grad(got, variables, upstream)
        maxima.append(
            max(error(got, expected), *(error(a, b) for a, b in zip(actual, grad, strict=True)))
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            val = module.out[i](e)
            g = module.match_gate(h, val, e, i)
            mixed = module.inject(h, e, i)
        assert g.dtype == torch.float32 and val.dtype == torch.bfloat16
        assert torch.equal(mixed[0], h[0]) and torch.isfinite(mixed).all()
        assert all(torch.isfinite(t).all() for t in torch.autograd.grad(mixed, variables, upstream))
        bf16.append(error(mixed, h + g * val))
    assert flops == [132352, 132352] and max(maxima + bf16) < TOL, (flops, maxima, bf16)
    return dict(
        sites=[1, 10],
        gate="float32",
        tied_key=True,
        main_and_grad_max=max(maxima),
        bf16_equation_max=max(bf16),
        dropped_identity="exact",
        counted_per_token=flops,
    )


def sink_checks():
    """Test both signatures, ragged packed masks, negative control and rectangular reads."""

    def modern(q, k, v, *, block_mask, enable_gqa, return_aux=None, return_lse=False):
        assert enable_gqa and return_aux.lse and not return_lse
        return q, SimpleNamespace(lse=123)

    def legacy(q, k, v, *, block_mask, enable_gqa, return_lse=False):
        assert enable_gqa and return_lse
        return q, 123

    for api, fn in (("return_aux", modern), ("return_lse", legacy)):
        selected, wrapped = lse_adapter(fn, SimpleNamespace)
        assert selected == api and wrapped(1, 2, 3, None) == (1, 123)
    assert flex_lse_api() is flex_lse_api()
    out = {}
    for dtype in (torch.float32, torch.bfloat16):
        torch.compiler.reset()
        out[str(dtype)] = sink_preflight(
            DEVICE, backend="aot_eager", lengths=(137, 1024), dtype=dtype, check_negative=True
        )
    torch.compiler.reset()
    torch.manual_seed(7742)
    peak = 0.0
    for width in (17, 129):
        for size in (1, 3, width):
            q = torch.randn(1, 8, size, 64, requires_grad=True)
            k, v = [torch.randn(1, 4, width, 64, requires_grad=True) for _ in range(2)]
            sink = torch.linspace(-9.0, 9.0, 8, requires_grad=True)
            xs = q, k, v, sink
            legal = (
                torch.arange(width)[None, None, :] <= torch.arange(width - size, width)[None, :, None]
            )
            if size > 1:
                legal[:, 0, :] = False
            real = dense_sink(*xs, legal)
            oracle, _ = explicit_oracle(*xs, legal)
            grad = torch.randn_like(q) * 0.125
            a = torch.autograd.grad(real, xs, grad)
            b = torch.autograd.grad(oracle, xs, grad.double())
            peak = max(peak, error(real, oracle), *(error(x, y) for x, y in zip(a, b, strict=True)))
            if size > 1:
                assert not real[:, :, 0].count_nonzero() and not a[0][:, :, 0].count_nonzero()
    assert peak <= TOL
    # A CUDA job must abort before making an optimizer if the preflight raises.
    fake = SimpleNamespace(type="cuda")
    m = SimpleNamespace(has_sink=True, train=lambda: None)
    with (
        patch.object(pilot, "sync"),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        patch.object(pilot, "sink_preflight", side_effect=ArithmeticError("preflight")) as pre,
        patch.object(pilot, "optimizer", side_effect=AssertionError("optimizer reached")),
    ):
        for compiled in (True, False):
            try:
                pilot.train(m, None, fake, compiled)
            except ArithmeticError as exc:
                assert str(exc) == "preflight"
            else:
                raise AssertionError("C1 continued after failed preflight")
        assert pre.call_count == 2 and pre.call_args.kwargs["lengths"] == (137, 1024)
    out.update(
        rectangular_max=peak,
        injected_preflight_failures=2,
        cuda_executed=False,
        signatures=["return_lse", "return_aux"],
    )
    return out


def optimizer_checks():
    """FP64 row oracle, sign masks, per-parameter EMA, skipped gradients and resume."""
    torch.manual_seed(9003)
    peak = drift = weight_error = moment_error = 0.0
    aligned = tested = 0
    exact_w = torch.tensor([1.0, 1.0, -1.0, -1.0, 0.0, 1.0, -1.0])
    exact_u = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, 0.0, 0.0])
    assert torch.equal(
        cautious_source(exact_w, exact_u), torch.tensor([1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    )

    def oracle(u, previous):
        u = u.double()
        state = 0.95 * previous + 0.05 * u.square().mean(-1, True)
        changed = u / (state.sqrt() + 1e-8)
        out = changed * (u.norm() / changed.norm().clamp_min(1e-30))
        return out, state

    for r, c in ((7, 19), (31, 8), (13, 13)):
        # Zero rows, zero matrices and very unequal per-matrix magnitudes.
        x = torch.randn(4, r, c)
        x[0].zero_()
        x[1, ::3].zero_()
        x[2] *= 0.03
        x[3] *= 7.0
        ema = torch.rand(4, r, 1)
        ref = [oracle(z, state.double()) for z, state in zip(x, ema, strict=True)]
        update = normalize_rows(x, ema)
        assert not update[0].count_nonzero() and not update[1, ::3].count_nonzero()
        for got, (wanted, _state), initial in zip(update, ref, x, strict=True):
            peak = max(peak, error(got.double(), wanted))
            drift = max(
                drift,
                float(
                    (got.double().norm() - initial.double().norm()).abs()
                    / initial.double().norm().clamp_min(1e-20)
                ),
            )
        for cwd in (False, True):
            ps = [torch.nn.Parameter(torch.randn(r, c)) for _ in range(3)]
            lr, wd = 0.012, 0.03

            def make(params, lr=lr, wd=wd, cwd=cwd):
                return Muon(
                    [dict(params=params, lr=lr, momentum=0.95, weight_decay=wd, normuon=True, cwd=cwd)]
                )

            opt = make(ps)
            states = [torch.zeros(r, 1, dtype=torch.float64) for p in ps]
            ms = [torch.zeros_like(p) for p in ps]
            for i in range(5):
                indices = [0, 2] if i == 1 else [0, 1, 2]
                before = [p.detach().clone() for p in ps]
                opt.zero_grad(set_to_none=True)
                look = []
                for j in indices:
                    grad = torch.randn_like(ps[j])
                    if i == 0 and j == 2:
                        grad.zero_()
                    ps[j].grad = grad
                    ms[j].lerp_(grad, 1.0 - 0.95)
                    look.append(grad.lerp(ms[j], 0.95))
                # Same polar5 as C0, then FP64 direct Frobenius ratio per matrix.
                polar = polar5(torch.stack(look))
                opt.step()
                for j, u in zip(indices, polar, strict=True):
                    direct, states[j] = oracle(u, states[j])
                    # Evaluate the CWD sign independently, including zeros.
                    w = before[j].double()
                    mask = ((w > 0) & (direct > 0)) | ((w < 0) & (direct < 0))
                    source = w * mask if cwd else w
                    expected = w - lr * wd * source - lr * direct
                    state = opt.state[ps[j]]
                    assert state["row_ema"].dtype == torch.float32 and state["row_ema"].shape == (r, 1)
                    moment_error = max(moment_error, error(state["row_ema"].double(), states[j]))
                    weight_error = max(weight_error, error(ps[j].double(), expected))
                    if cwd:
                        tested += mask.numel()
                        aligned += int(mask.sum())
                if i == 1:
                    assert torch.equal(ps[1], before[1]) and opt.state[ps[1]]["step"] == 1
                if i == 2:
                    saved = copy.deepcopy(opt.state_dict())
                    ps = [torch.nn.Parameter(p.detach().clone()) for p in ps]
                    opt = make(ps)
                    opt.load_state_dict(saved)
            assert [opt.state[p]["step"] for p in ps] == [5, 4, 5]
    assert 0 < aligned < tested
    assert peak < 1e-5 and drift < 1e-6 and weight_error < 1e-6 and moment_error < 1e-6, (
        peak,
        drift,
        weight_error,
        moment_error,
    )
    return dict(
        direction_max=peak,
        frobenius_relative=drift,
        update_max=weight_error,
        state_max=moment_error,
        sign_tests=tested,
        aligned=aligned,
        exact_zero_mask=True,
        skipped_parameter_preserved=True,
        resumed_state=True,
    )


def paired_costs(rows):
    assert [r["model"] for r in rows] == list(NAMES)
    assert all(r["params"] == 60_310_672 and r["mtp_params"] == 3_672_704 for r in rows)
    for r in rows:
        assert r["counted_inference"] == r["flops_token"]
        assert r["counted_train_forward"] == r["train_forward_flops_token"]
        assert r["counted_train_total"] == r["train_total_matrix_token"]
        assert r["counter_context"] == 1024
    dense, *kora = rows
    assert dense["matrix_plus_conv_token"] == 138_413_056 and dense["kv_all_bf16_bytes"] == 13 * 2**20
    assert all(
        r["matrix_plus_conv_token"] == 119_924_866
        and r["flops_token"] == 119_826_562
        and r["kv_all_bf16_bytes"] == 13_893_632
        and r["canon_fp32_bytes"] == 147456
        and r["value_slopes"] == 44
        and r["unet_params"] == 12
        for r in kora
    )
    assert [r["folded_gains"] for r in kora] == [56, 152, 56, 56, 56, 56]
    assert [r["normuon_state_bytes"] for r in kora] == [0, 0, 0, 0, 208320, 208320]
    return dict(
        main_params=56_637_968,
        draft_params=3_672_704,
        trainable=60_310_672,
        vanilla_overhead_pct=dense["matrix_plus_conv_token_vs_C0_pct"],
        ffn_parameter_difference=dense["ffn_params"] - kora[0]["ffn_params"],
        normalizer_rows=52_080,
    )


@torch.no_grad()
def full_shape_optimizer_checks():
    """Compare two steps per physical Kora shape to a separate double-precision update."""
    torch.manual_seed(9059)
    items = []
    for r, c in ((512, 512), (512, 2256), (512, 2304), (2256, 512), (2304, 512)):
        p = torch.nn.Parameter(torch.randn(r, c) * 0.02)
        lr = 0.02 * max(1, r / c) ** 0.5
        wd = 0.03
        optimizer = Muon([dict(params=[p], lr=lr, weight_decay=wd, normuon=True, cwd=True)])
        avg = torch.zeros(r, 1, dtype=torch.float64)
        m = torch.zeros_like(p)
        for step in (1, 2):
            saved = p.clone()
            p.grad = torch.randn_like(p)
            m.lerp_(p.grad, 0.05)
            u = polar5(p.grad.lerp(m, 0.95)[None]).squeeze(0).double()
            avg = avg * 0.95 + u.square().mean(-1, True) * 0.05
            direction = u / (avg.sqrt() + 1e-8)
            direction.mul_(u.norm() / direction.norm())
            mask = (direction.sign() == saved.sign()) & (direction != 0) & (saved != 0)
            expected = saved.double() - lr * wd * saved.double() * mask - lr * direction
            optimizer.step()
            state = optimizer.state[p]["row_ema"].double()
            error = float((expected - p.double()).abs().max())
            redir = (saved.double() - p.double()) / lr - wd * saved.double() * mask
            drift = float((redir.norm() / u.norm() - 1.0).abs())
            item = dict(
                shape=[r, c],
                step=step,
                max_weight_error=error,
                drift=drift,
                row_error=float((state - avg).abs().max()),
                signs=p.numel(),
                agreed=mask.sum().item(),
            )
            assert error < 1e-6 and drift < 1e-6 and item["row_error"] < 1e-6
            items.append(item)

    return dict(
        cases=items,
        coordinates=sum(z["signs"] for z in items),
        peak_error=max(z["max_weight_error"] for z in items),
        max_norm_drift=max(z["drift"] for z in items),
    )
