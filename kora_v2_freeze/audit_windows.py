"""Independent window, long-context, BOS, speculative verifier and ablation oracles."""

from __future__ import annotations

import torch

from audit_models import TOL, cache_error, decode_error, error, seeded_model, activate_taps
from v11_cache import GreedyState
from v11_core import BOS, V, flex_builder, masks, sliding_mask, full_probs


@torch.inference_mode()
def rope_and_packing(m):
    """Check all coordinates, including the unrotated high half of each half-head."""
    x = torch.randn(1, 23, 8, 64)
    phase = m.rope[:, :23].unsqueeze(1).unsqueeze(-2)
    expected = x.clone()
    pairs = 16 if m.partial else 32
    for j in range(pairs):
        a, b = x[..., j], x[..., j + 32]
        co, si = phase[..., j].unbind()
        expected[..., j] = a * co - b * si
        expected[..., j + 32] = b * co + a * si
    for layer in m.layers:
        assert torch.equal(layer.rotate(x, tuple(phase)), expected)
    if m.partial:
        assert torch.equal(expected[..., 16:32], x[..., 16:32])
        assert torch.equal(expected[..., 48:], x[..., 48:])
    if m.fast:
        assert sum(p.numel() for p in m.fast.parameters()) == 12
        assert [getattr(b.post, "folded", 0) for b in m.layers] == [0] * 10 + [6, 6]
        # Equivalence of the folded FFN gains to ordinary channelwise gains.
        for b in m.layers[-2:]:
            z = torch.randn(1, 19, 512)
            z0 = b.post(z)
            assert torch.equal(z0, torch.nn.functional.rms_norm(z, (512,), eps=1e-5))
            gains = torch.ones(512)
            gains[-6:] = torch.linspace(0.7, 1.3, 6)
            conv = b.canon[1]
            saved = conv.weight.clone()
            try:
                rel = torch.arange(19)[None]
                ref = conv(z0 * gains, rel)
                conv.weight.mul_(gains)
                assert error(conv(z0, rel), ref) < TOL
            finally:
                conv.weight.copy_(saved)
    return dict(pairs=pairs, offset=32, layers=12, passthrough=64-2*pairs, max_abs=0.0)


@torch.inference_mode()
def long_isolation(m):
    """Nontrivial document edits with a retained span longer than a local window."""
    m.eval()
    g = torch.Generator().manual_seed(90214)
    rows = []
    for trial in range(3 if m.fast or m.window else 1):
        ids = torch.randint(V, (1, 1024), generator=g)
        # Keep a 381-token and a 340-token span. Randomize all other document cuts.
        changes = torch.rand(1024, generator=g) < 0.045
        changes[93:474] = False
        changes[515:855] = False
        changes[[0, 62, 63, 64, 92, 474, 514, 855, 998]] = True
        ids[0, changes] = BOS
        before, after = ids.clone(), ids.clone()
        before[:, :514] = torch.randint(V, (1, 514), generator=g)
        after[:, 417:] = torch.randint(V, (1, 607), generator=g)

        def observe(x):
            prepared = masks(x, None, False)
            h, info = m.features(x, prepared=prepared)
            pointer = info["pointer"]
            p = full_probs(m.head(h), pointer)
            return (h, p, pointer["lam"], pointer["alpha"], *m.drafts(h, x, prepared),
                    *(v["slots"] for v in info["semantic"].values()),
                    *(v["ids"] for v in info["moe"].values()))

        base = observe(ids)
        prefix = observe(before)
        cross = max(error(x[:, 514:], y[:, 514:]) for x, y in zip(base, prefix, strict=True))
        del prefix
        suffix = observe(after)
        future = max(error(x[:, :417], y[:, :417]) for x, y in zip(base, suffix, strict=True))
        del suffix, base
        assert cross == future == 0.0, (m.name, trial, cross, future)
        rows.append(dict(resets=int(changes.sum()), cross_bos=cross, future=future))
    return dict(context=1024, layouts=rows, future=0.0, cross_bos=0.0)


@torch.inference_mode()
def window_masks(m):
    """Compare every cell of both real mask callbacks against an independent truth table."""
    assert m.variant == "E3"
    m.eval()
    t = m.c.context
    x = torch.randint(V, (2, t))
    x[:, 0] = BOS
    x[1, [1, 2, 256, 511, 512, 966]] = BOS
    docs = (x == BOS).cumsum(-1)
    q = torch.arange(t)[None, :, None]
    k = torch.arange(t)[None, None, :]
    b = torch.arange(2)[:, None, None]
    global_truth = (k <= q) & (docs[:, :, None] == docs[:, None, :])
    local_truth = global_truth & (k >= q - 255)
    _, packed = masks(x, None, False, flex_builder(backend="eager", window=m.window))
    assert packed.block is not packed.local.block
    for obj, truth in ((packed, global_truth), (packed.local, local_truth)):
        actual = obj.block.mask_mod(b, torch.tensor(0), q, k)
        assert torch.equal(actual, truth)
    _, dense = masks(x, None, False)
    assert torch.equal(dense, global_truth)
    assert torch.equal(sliding_mask(dense, x, None, m.window), local_truth)
    assert local_truth[0, 256, 1] and not local_truth[0, 256, 0]
    assert global_truth[0, 1023, 0] and not local_truth[0, 1023, 0]
    # Verify the actual layer arguments and CopyDoc through a direct forward.
    seen, hooks = [], []
    for layer in m.layers:
        hooks.append(layer.register_forward_pre_hook(lambda module, args: seen.append(args[2])))
    try:
        _, info = m.features(x[:1])
    finally:
        for hook in hooks:
            hook.remove()
    assert len(seen) == 12 and len({id(a) for a in seen}) == 2
    for i, mask in enumerate(seen):
        assert torch.equal(mask, (global_truth if (i + 1) % 4 == 0 else local_truth)[:1])
    alpha = info["pointer"]["alpha"]
    assert alpha.shape[-1] == t and float(alpha[0, -1, 1]) > 0
    assert not alpha[0, :, 0].count_nonzero()
    return dict(context=t, window=256, shared_masks=2, verified_cells=2*2*t*t,
                global_layers=[3, 7, 11], local_layers=list(m.local_layers),
                full_edges=int(global_truth[0].sum()), local_edges=int(local_truth[0].sum()),
                copydoc_distance=t-2, copydoc_mass=float(alpha[0, -1, 1]))


def fork_cache(old):
    new = old.model.make_cache()
    for name in ("pos", "start", "last_key", "last_alignment", "streams"):
        x = getattr(old, name)
        setattr(new, name, x.clone() if isinstance(x, torch.Tensor) else x)
    for name in ("kv", "ids", "copy_kv", "conv", "fast"):
        x = getattr(old, name)
        if x is not None:
            getattr(new, name).copy_(x)
    return new


@torch.inference_mode()
def ring_transactions(m):
    """At the edge, a rejected BOS must leave the overwritten row recoverable."""
    assert m.variant == "E3"
    m.eval()
    old = m.cache_dtype
    cases = []
    try:
        for dtype in (torch.float32, torch.bfloat16):
            m.cache_dtype = dtype
            torch.manual_seed(435)
            prompt = torch.randint(V, (1, 1024))
            prompt[:, 0] = BOS
            cache = m.make_cache()
            for length in (255, 256, 257, 511, 512, 767, 768):
                m.features(prompt[:, cache.pos:length], cache=cache)
                assert cache.pos == length
                assert all(cache.layers[i].size(-2) == (1024 if i in (3, 7, 11) else 256)
                           for i in range(12))
                peak = 0.0
                for tile in (torch.tensor([[34, BOS]]), torch.tensor([[34, 57]])):
                    for keep in range(3):
                        verify, serial = fork_cache(cache), fork_cache(cache)
                        verify.begin(2)
                        m.features(tile, cache=verify)
                        assert len(verify.pending["windows"]) == 9
                        for i in m.local_layers:
                            assert torch.equal(verify.layers[i], cache.layers[i])
                        verify.finish(keep)
                        for j in range(keep):
                            m.features(tile[:, j:j+1], cache=serial)
                        peak = max(peak, cache_error(verify, serial))
                        for i in m.local_layers:
                            peak = max(peak, error(verify.chronological(i), serial.chronological(i)))
                        tail = torch.tensor([[123]])
                        peak = max(peak, error(m(tail, cache=verify)[0], m(tail, cache=serial)[0]),
                                   cache_error(verify, serial))
                # Test actual MTP decisions, including rewind of the last ring slot.
                decisions = {}
                if length in (255, 511):
                    serial = GreedyState(m, prompt[:, :length])
                    current, correct = serial.single(), serial.single()
                    for ok in (False, True):
                        speculative = GreedyState(m, prompt[:, :length])
                        choice = correct if ok else torch.full_like(correct, BOS)
                        result = speculative.speculate(choice)
                        expected = serial
                        if not ok:
                            expected = GreedyState(m, prompt[:, :length])
                            assert torch.equal(expected.single(), current)
                        assert result.size(1) == 1 + int(ok) and speculative.accepted == int(ok)
                        assert torch.equal(result, torch.cat([current, correct], 1)[:, :result.size(1)])
                        decisions["accept" if ok else "reject"] = decode_error(expected, speculative)
                    peak = max(peak, *decisions.values())
                assert peak <= TOL, (dtype, length, peak)
                cases.append(dict(dtype=str(dtype), position=length, staged_writes=9,
                                  decisions=decisions, transactions=6, max_abs=peak))
    finally:
        m.cache_dtype = old
    return dict(cases=cases, maximum=max(c["max_abs"] for c in cases),
                total=sum(c["transactions"] for c in cases), committed_lengths=[0, 1, 2])


@torch.inference_mode()
def sequential_window():
    """Token-by-token reference over two wraparounds and a multi-document compaction."""
    m = seeded_model("E3").eval()
    activate_taps(m)
    torch.manual_seed(154)
    x = torch.randint(V, (1, 1024))
    x[:, [0, 127, 653]] = BOS
    complete, serial = m.make_cache(), m.make_cache()
    expected = m(x, cache=complete)[0]
    tokens = [m(part, cache=serial)[0] for part in x.split(1, 1)]
    decoded = torch.cat(tokens, 1)
    peak = max(error(expected, decoded), cache_error(complete, serial))
    assert peak <= TOL, peak
    # Reclaim two documents. The live document still exceeds the ring length.
    tail = torch.tensor([[78, 42, 33]])
    fresh = m.make_cache()
    m.features(x[:, 653:], cache=fresh)
    actual = m(tail, cache=serial)[0]
    reference = m(tail, cache=fresh)[0]
    compact = max(error(actual, reference), cache_error(serial, fresh))
    assert compact <= TOL
    return dict(tokens=1024, batch=1, window=256, single_token_calls=len(tokens),
                log_probs=error(expected, decoded), maximum=peak, reclaim_error=compact,
                live_document_before_append=371)


def no_draft():
    """Prove equal main outputs and gradients against E1 with only its auxiliary term removed."""
    from unittest.mock import patch
    from audit_models import sample
    from v11_core import likelihood
    from v11_eval import draft_probe

    x, y = sample(1, 347, 3271)
    x[:, 1:320] = torch.where(x[:, 1:320] == BOS, 37, x[:, 1:320])
    y[:, :319] = x[:, 1:320]
    draws = (torch.ones(1, 1, 1), torch.ones_like(x, dtype=torch.float32))
    joint, standalone = seeded_model("E1"), seeded_model("E4")
    main_state = {k: v for k, v in joint.state_dict().items() if not k.startswith("mtp.")}
    assert main_state.keys() == standalone.state_dict().keys()
    assert all(torch.equal(p, standalone.state_dict()[k]) for k, p in main_state.items())
    assert standalone.mtp is None and not standalone.k
    with torch.inference_mode():
        old, _ = joint.eval()(x)
        new, _ = standalone.eval()(x)
        assert torch.equal(old, new)
        assert draft_probe(standalone, None, torch.device("cpu"), 1) == dict(applicable=False, k=0)
    joint.train()
    standalone.train()
    h, info = joint.features(x, draws=draws)
    mix, base, penalty = likelihood(h, joint.emb.weight[:V], y, info["pointer"],
                                    joint.c.chunk_tokens, z_loss=joint.c.z_loss)
    n = (y >= 0).sum()
    ref = (mix + penalty).sum() / n + joint.anchor * (base.sum() / n)
    ref.backward()
    with patch.object(standalone, "drafts", side_effect=AssertionError("draft forward")), \
            patch("v11_models.chunked_loss_ce", side_effect=AssertionError("draft CE")):
        actual, stats = standalone.objective(x, y, draws=draws)
        assert not stats["draft_losses"].numel() and len(stats["loss_parts"]) == 2
        actual.backward()
    gradients = dict(joint.named_parameters())
    deltas = [error(p.grad, gradients[name].grad) for name, p in standalone.named_parameters()]
    assert torch.equal(ref, actual) and max(deltas) == 0.0
    return dict(applies_to="E4", main_init_exact=True, main_distribution_exact=True,
                reference="E1 main and anchor only", loss_abs=error(ref, actual),
                gradients=len(deltas), gradient_max_abs=max(deltas),
                draft_params=0, draft_forward_calls=0, draft_ce_calls=0, draft_applicable=False)
