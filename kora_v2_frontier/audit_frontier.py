"""Independent algebra, memory, folding and optimizer tests for the five arms."""

from __future__ import annotations

import copy
from unittest.mock import patch

import torch
from torch.nn import functional as F

from audit_models import TOL, error, fingerprint, sample, seeded_model
from v10_contract import NAMES
from v10_core import BOS, MTP, Block, DepthRoute, Static, V, masks
from v10_frontier import (
    CanonConv,
    FoldedNorm,
    FrontierBlock,
    HyperConnection,
    ValueRoute,
    SinglePassHC,
)
from v10_optim import HIDDEN, Muon, cautious_source, normalize_rows, partition, polar5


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
    if m.variant in ("D1", "D2"):
        # Seed 4829, archived B3 with payload 9094f9bc. RoPE is nonpersistent.
        assert fingerprint(m) == "5e77bf32407d0f326da562a6297fbe019b6fc21047603c8613711c8a4cd38042"
    assert all(p.requires_grad for p in m.parameters())
    assert sum(p.numel() for p in m.parameters()) == 60_310_672
    assert type(m.mtp) is MTP and type(m.mtp.block) is Block
    assert m.mtp.block.c.ff == 1536 and sum(p.numel() for p in m.mtp.parameters()) == 3_672_704
    assert all((b.output_gate is None) == (m.variant == "D0") for b in m.layers)
    assert m.balanced == (m.variant in ("D2", "D3", "D4"))
    assert m.unet == (m.variant == "D0")
    assert m.streams == (4 if m.variant == "D3" else 2)
    ids = torch.tensor([[BOS, 12, 57, 57, 12, 91, 23, BOS, 383]])
    z = torch.randn(1, 9, 512)
    assert torch.equal(m.head(z), F.linear(z, m.emb.weight[:-1]))
    widths = []
    peak = 0.0
    for i, block in enumerate(m.layers):
        assert block.q.weight.shape == (512, 512) and block.kv.weight.shape == (512, 512)
        assert block.qn.weight.shape == block.kn.weight.shape == (64,)
        if m.variant == "D3":
            expect = 2176 if i in (8, 9, 11) else 2208
        else:
            expect = 2256 if i in (8, 9, 11) or (not m.unet and i == 10) else 2304
        assert type(block) is FrontierBlock and len(block.hc) == len(block.canon) == 2
        assert all(type(u) is (SinglePassHC if m.streams == 4 else HyperConnection) for u in block.hc)
        assert all(type(u) is CanonConv for u in block.canon)
        folded = (4 * int(i > 0) + 2 * int(i < 6)) if m.unet else (12 if m.fast and i == 9 else 0)
        assert getattr(block.pre, "folded", 0) == folded and block.partial == (not m.unet)
        if not m.unet:
            assert block.output_gate.weight.shape == (8, 512)
        expected = F.linear(F.linear(z, block.up.weight).clamp_min(0.0).square(), block.down.weight)
        assert block.down.in_features == block.c.ff == expect
        assert block.up.out_features == expect
        widths.append(expect)
        peak = max(peak, error(expected, block.mlp(z)))
    assert peak <= TOL
    m.eval()
    assert m.anchor == 0.08 and m.sem_mode == "xor"
    assert m.c.static_layers == (1, 10) and m.c.readers == (3, 6, 9)
    assert len(m.depth) == 11 and m.bank.u.shape == (4, 64, 16)
    assert m.pointer.guard and m.pointer.witness is not None
    assert type(m.memory) is Static
    assert all(type(r) is (ValueRoute if m.unet else DepthRoute) for r in m.depth.values())
    assert sum(widths) == (27_504 if m.unet else 26_400 if m.streams == 4 else 27_456)
    if m.unet:
        assert len(m.skip_gates) == 6
    else:
        assert m.skip_gates is None
    # The load report may permute entire (ID, weight) pairs only.
    site = m.semantic["3"].train()
    detail = {}
    normed, indices, probs, _ = site.route(z, m.bank)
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
    adam, muon = partition(m)
    trunk = {id(p) for g in muon for p in g["params"]}
    assert len(trunk) == 60
    assert trunk == {id(p) for key, p in m.named_parameters() if HIDDEN.fullmatch(key)}
    assert all(g["normuon"] and g["cwd"] for g in muon)
    assert sum(len(g["params"]) for g in muon if g["split"]) == (24 if m.balanced else 0)
    assert all(id(m.emb.weight) != id(p) for g in muon for p in g["params"])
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
        b3_initialization=(m.variant in ("D1", "D2")),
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
        with patch("v10_models.PrefixRouting", return_value=None):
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
    """Verify that non-unit gains commute with all four Canon taps."""
    torch.manual_seed(131)
    x = torch.randn(2, 31, 512)
    rel = torch.arange(31).expand(2, -1) % 7
    gain = torch.randn(512)
    errors = []
    for n in (2, 4, 6, 12):
        folded = FoldedNorm(512, n)
        scale = torch.ones_like(gain)
        scale[-n:] = gain[-n:]
        with torch.no_grad():
            folded.weight.copy_(gain[:-n])
            ref = F.rms_norm(x, (512,), gain, eps=1e-5)
            a, b = CanonConv(512), CanonConv(512)
            a.weight.normal_(std=0.2)
            b.weight.copy_(a.weight * scale)
            errors.append(error(a(ref, rel), b(folded(x), rel)))
    assert max(errors) < TOL
    base, fast = seeded_model("D2").eval(), seeded_model("D4").eval()
    with torch.no_grad():
        x, _ = sample(1, 71)
        expected = base(x)[0]
        active = error(expected, fast(x)[0])
        fast.fast.gate.zero_()
        shadow = error(expected, fast(x)[0])
    assert active > 0.0 and shadow == 0.0
    return dict(max_abs=max(errors), tail_sizes=[2, 4, 6, 12],
                d4_active=active, zero_gate_vs_d2=shadow)


def rope_check():
    """Compare Q and K to independent complex multiplication on the original grid."""
    m = seeded_model("D1")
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
    d0, d1, d2, d3, d4 = rows
    for r in rows:
        assert r["counted_inference"] == r["flops_token"]
        assert r["counted_train_forward"] == r["train_forward_flops_token"]
        assert r["counted_train_total"] == r["train_total_matrix_token"]
        assert r["kv_all_bf16_bytes"] == 13_893_632 and r["canon_fp32_bytes"] == 147_456
        assert r["value_intercepts"] == 44
    assert d0["ffn_params"] - d1["ffn_params"] == d1["gate_params"] == 49_152
    assert d0["unet_params"] + d0["value_slopes"] == d0["folded_gains"] == 56
    assert d2["ffn_params"] - d3["ffn_params"] == d3["mhc_params"] - d2["mhc_params"] == 1_081_344
    assert d4["folded_gains"] == d4["fast_params"] == 12
    assert d1["optimizer_moment_bytes"] - d2["optimizer_moment_bytes"] == 67_110_912
    assert d4["fast_bf16_bytes"] == 16_384 and d4["fast_bf16_peak_committed_plus_staged_bytes"] == 49_152
    return dict(d1_gate_exchange=49_152, d3_mixer_exchange=1_081_344, d4_gain_exchange=12,
                all_counted=True, kv_mib=13.25, optimizer_saved_bytes=67_110_912)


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


def shifted_checks(m):
    """Cover every sign corner of the bounded kernel and the actual depth wiring."""
    assert m.streams == 4 and m.variant == "D3"
    torch.manual_seed(267)
    m.eval()
    layer = m.layers[0].hc[0]
    rows = cols = spectral = action = 0.0
    minimum = 1.0
    tested = 0
    with torch.no_grad():
        def observe(b):
            nonlocal rows, cols, spectral, minimum, tested
            matrix = b.reshape(-1, 4, 4).double()
            assert torch.isfinite(matrix).all()
            minimum = min(minimum, float(matrix.min()))
            rows = max(rows, float((matrix.sum(-1) - 1).abs().max()))
            cols = max(cols, float((matrix.sum(-2) - 1).abs().max()))
            spectral = max(spectral, float(torch.linalg.svdvals(matrix).amax()))
            tested += len(matrix)

        signs = torch.arange(65_536)[:, None].bitwise_right_shift(torch.arange(16)) & 1
        corners = (2 * signs.float() - 1).view(-1, 4, 4) * 1.0e30
        for tile in corners.split(4096):
            observe(layer.balance(tile))
        for magnitude in (0.0, 0.2, 1.0, 3.0, 1e4, 1e20):
            observe(layer.balance(torch.randn(1024, 4, 4) * magnitude))

        # Trace the actual two branches of each layer, including the final output.
        history, hooks = [], []
        def capture(mod, args, result):
            x, supplied = args
            read, controls = result
            a, b, c = controls
            assert (supplied is None) if not history else (supplied is history[-1])
            prev = x.new_tensor([0.4, 0.3, 0.2, 0.1]) if not history else history[-1]
            expected = (prev[..., None].double() * x.double()).sum(-2)
            assert error(read.double(), expected) <= 1e-6
            assert float((a.sum(-1) - 1).abs().amax()) < 1e-6 and 0.0 < float(c.min()) <= float(c.max()) < 2.0
            observe(b)
            history.append(a)
        for block in m.layers:
            for mod in block.hc:
                hooks.append(mod.register_forward_hook(capture))
        try:
            m.features(sample(2, 69)[0])
        finally:
            for hook in hooks:
                hook.remove()
        assert len(history) == 24
        x = torch.randn(2, 29, 4, m.c.d) * 0.3
        delta = torch.randn(2, 29, m.c.d) * 0.3
        for unit in (hc for block in m.layers for hc in block.hc):
            controls = unit.predict(x)
            a, b, c = controls
            actual, forwarded = unit.write(x, controls, delta)
            expected = b.double() @ x.double() + c[..., None].double() * delta[..., None, :].double()
            assert forwarded is a
            action = max(action, error(actual.double(), expected))
        assert minimum > 0 and max(rows, cols, action) <= 1e-6 and spectral <= 1.000001

    # Vary X[l] while holding A[l-1] fixed. The mixed vector must still
    # depend linearly on X[l], but its coefficients cannot depend on H[l].
    before = torch.randn(1, 3, 4, 512, requires_grad=True)
    current = torch.randn_like(before, requires_grad=True)
    previous = layer.predict(before)[0]
    here = m.layers[0].hc[1]
    mixed, control = here(current, previous)
    w = torch.randn_like(mixed)
    past, now, wrong = torch.autograd.grad(
        (mixed * w).sum(), (before, current, here.proj.weight), allow_unused=True
    )
    assert wrong is None and past.abs().max() > 0
    derivative = error(now, previous.detach()[..., None] * w[..., None, :])
    assert derivative == 0.0
    with torch.no_grad():
        saved = here.proj.weight[:4].clone()
        try:
            here.proj.weight[:4].mul_(-20)
            again, new_controls = here(current, previous)
            assert torch.equal(again, mixed) and not torch.equal(control[0], new_controls[0])
        finally:
            here.proj.weight[:4].copy_(saved)
    return dict(modules=24, shift_edges=23, first=[0.4, 0.3, 0.2, 0.1],
                previous_gradient_max=float(past.abs().max()), current_predictor_gradient=False,
                read_jacobian_error=derivative, current_projection_intervention=0.0,
                terminal_a_read=True, samples=tested, extreme_sign_corners=len(corners), iterations=20,
                minimum_entry=minimum, row_error=rows, column_error=cols, spectral_norm=spectral,
                action_error=action)
