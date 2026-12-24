"""Differentiation, segmentation, long-horizon and transactional E2 oracles."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from audit_models import TOL, cache_error, error, fingerprint, sample, seeded_model
from v11_core import BOS, V
from v11_fast import CHUNK, MAX_ALPHA, MAX_BETA, delta_serial, delta_step, delta_wy


def parity():
    """Mask and adjoint tests include incoming carry, odd tiles and consecutive resets."""
    torch.manual_seed(1957)
    cases = []
    peak = leakage = 0.0
    for i, t in enumerate((1, 2, 13, 31, 63, 64, 65, 127, 128, 137, 255, 513, 1024)):
        b, h, d, dv = 2, 4, 32, 64
        k = F.normalize(torch.randn(b, t, h, d), dim=-1)
        v = torch.randn(b, t, h, dv).tanh()
        alpha = torch.tensor([0.78, 0.91, 0.97, 0.994])
        beta = torch.tensor([0.87, 0.11, 0.50, 0.75])
        init = torch.randn(b, h, d, dv) * 0.2
        bos = torch.rand(b, t) < (0.03 if t > 128 else 0.16)
        bos[0, 0], bos[1, 0] = False, True
        cut = t // 2
        if t > 2:
            bos[:, cut] = True
        if t > 65:
            bos[1, 62:65] = True
        if i % 3 == 0:
            bos[0, -1] = True
        if t == 513:
            bos[1, cut + 1:] = False
        args = tuple(z.requires_grad_() for z in (k, v, alpha, beta, init))
        out, end = delta_wy(k, v, alpha, beta, bos, init)
        ref, target = delta_serial(k, v, alpha, beta, bos, init)
        out_err, end_err = error(out, ref), error(end, target)
        assert not out[bos].count_nonzero() and not ref[bos].count_nonzero()
        if bos[:, -1].any():
            assert not end[bos[:, -1]].count_nonzero()
        # A unit-norm random adjoint on each output avoids length-scaled tolerances.
        u, w = torch.randn_like(out), torch.randn_like(end)
        u, w = u / u.norm(), w / w.norm()
        left = torch.autograd.grad((out, end), args, (u, w), retain_graph=t > 2)
        right = torch.autograd.grad((ref, target), args, (u, w))
        grads = {key: error(g, r) for key, g, r in zip(
            ("key_query", "value", "alpha", "beta", "initial"), left, right, strict=True
        )}
        peak = max(peak, out_err, end_err, *grads.values())
        if t > 2:
            kg, vg, sg = torch.autograd.grad(out[:, cut:].sum() + end.sum(), (k, v, init))
            assert kg[:, :cut].count_nonzero() == vg[:, :cut].count_nonzero() == sg.count_nonzero() == 0, (i, t, cut, bos[:, cut])
            with torch.no_grad():
                for scan in (delta_serial, delta_wy):
                    base, final = scan(k, v, alpha, beta, bos, init)
                    z, val, shifted = k.clone(), v.clone(), bos.clone()
                    z[:, :cut].neg_()
                    val[:, :cut].add_(0.4)
                    shifted[:, :cut] = ~shifted[:, :cut]
                    edited, finish = scan(z, val, alpha, beta, shifted, init * -2)
                    leakage = max(leakage, error(base[:, cut:], edited[:, cut:]), error(final, finish))
                    z, val, shifted = k.clone(), v.clone(), bos.clone()
                    z[:, cut:].neg_()
                    val[:, cut:].sub_(0.7)
                    shifted[:, cut:] = ~shifted[:, cut:]
                    edited, _ = scan(z, val, alpha, beta, shifted, init)
                    leakage = max(leakage, error(base[:, :cut], edited[:, :cut]))
        cases.append(dict(length=t, batch=b, resets=int(bos.sum()), output=out_err, state=end_err,
                          gradients=grads))
    assert leakage == 0 and peak <= TOL, (leakage, peak)
    return dict(chunk=CHUNK, cases=cases, maximum=peak, serial_and_chunked_leakage=leakage,
                adjoint="unit L2 probes on reads and final carry", boundary_gradient=0.0)


@torch.inference_mode()
def stability():
    """Stress both exact and rounded carries at the worst permitted decay and write."""
    torch.manual_seed(7321)
    h, d, dv, length = 4, 32, 64, 16_385
    alpha = torch.full((h,), MAX_ALPHA)
    beta = torch.full((h,), MAX_BETA)
    # Include aligned keys, cyclic orthogonal writes, random keys and zero keys.
    k = F.normalize(torch.randn(1, length, h, d), dim=-1)
    k[:, :, 0] = k[:, :1, 0].clone()
    k[:, :, 1] = torch.eye(d)[torch.arange(length) % d]
    k[:, :, 3].zero_()
    v = torch.randn(1, length, h, dv).sign()
    v[:, :, 0].fill_(1)
    bos = torch.zeros(1, length, dtype=torch.bool)
    initial = torch.zeros(1, h, d, dv)
    chunked, end = delta_wy(k, v, alpha, beta, bos, initial)
    assert torch.isfinite(chunked).all() and torch.isfinite(end).all()
    results = {}
    bound = MAX_BETA / (2 - MAX_BETA) * dv
    for rounded in (False, True):
        # Even BF16 rounding preserves contraction because (1+2^-8)*alpha < 1.
        factor = (1 + 2**-8) if rounded else 1.0
        limit = math.sqrt(factor**2 * bound / (1 - (factor * MAX_ALPHA)**2))
        state, maxima = initial, []
        for i in range(length):
            _, state = delta_step(state, k[:, i], v[:, i], alpha, beta, bos[:, i])
            if rounded:
                state = state.bfloat16().float()
            maxima.append(state.norm(dim=(-2, -1)))
        norms = torch.stack(maxima)
        assert torch.isfinite(norms).all() and float(norms.max()) <= limit
        assert state[:, 3].count_nonzero() == 0
        results["bf16" if rounded else "fp32"] = dict(peak_head_frobenius=float(norms.amax()),
                final_head_frobenius=norms[-1, 0].tolist(), bound_per_head=limit,
                contraction=factor * MAX_ALPHA)
        if not rounded:
            results["fp32"]["final_vs_wy"] = error(state, end)
            assert error(state, end) <= TOL
    return dict(steps=length, heads=h, max_alpha=MAX_ALPHA, max_beta=MAX_BETA,
                no_resets=True, finite=True, measurements=results)


@torch.inference_mode()
def recall(m):
    """Use the actual last reader to encode arbitrary controlled key/value bindings.

    Solve only for synthetic hidden inputs. All network weights remain untouched.
    The second half of a hidden row can specify a key independently of the first
    half's value code. On repeat, the key is present but its value code is absent.
    """
    torch.manual_seed(8505)
    site = m.semantic["9"]
    fast = m.fast
    frozen = fingerprint(m.bank)
    h, d, dv = fast.shape
    entities, gap = 16, 61
    # Addresses 0..15 carry data. The distractors address orthogonal keys.
    addresses = torch.cat((torch.tensor([0]), torch.arange(entities),
                           entities + torch.arange(gap) % (d - entities), torch.arange(entities)))
    ids = addresses[None].clone()
    ids[:, 0] = BOS
    length = ids.size(1)
    targets = torch.randperm(dv)[:entities]
    z = torch.zeros(length, 512, dtype=torch.float64)
    codes = F.one_hot(targets, dv).double()
    z[1:1 + entities, :256] = codes.repeat(1, h)
    z[1 + entities:-entities, :256] = torch.randn(gap, 256, dtype=torch.float64) * 0.1
    w = site.query.weight.double().reshape(h, 2, d, -1)[:, 0].reshape(h * d, -1)
    desired = F.one_hot(addresses, d).double().repeat(1, h)
    tail = w[:, 256:]
    z[:, 256:] = torch.linalg.solve(tail @ tail.T, (desired - z[:, :256] @ w[:, :256].T).T).T @ tail
    z = z.float().unsqueeze(0)
    normalized, _, _, q = site.route(z, m.bank)
    keys, values = fast.inputs(normalized, q)
    assert not values[:, -entities:].count_nonzero()
    actual = fast(normalized, q, ids).unflatten(-1, (h, dv))
    read = actual[0, -entities:]
    correct = int((read.argmax(-1) == targets[:, None]).sum())
    assert correct == entities * h and not actual[:, 0].count_nonzero()
    assert float(read.gather(-1, targets[:, None, None].expand(-1, h, 1)).min()) > 0
    # No association with a zero incoming carry. Explicitly compare against
    # the complete frozen reader including normalization, gate and projection.
    prefix = length - entities
    cache = m.make_cache()
    site(z[:, :prefix], {}, m.bank, layer="9", dynamic=fast, ids=ids[:, :prefix], cache=cache)
    stored = float(cache.fast.norm())
    token = z[:, prefix:prefix + 1]
    tok_id = ids[:, prefix:prefix + 1]
    base = site(token, {}, m.bank, layer="9")
    active = site(token, {}, m.bank, layer="9", dynamic=fast, ids=tok_id, cache=cache)
    cache.fast.zero_()
    reverted = site(token, {}, m.bank, layer="9", dynamic=fast, ids=tok_id, cache=cache)
    assert stored > 0 and error(base, active) > 0.0 and torch.equal(base, reverted)
    # Inserting BOS between the writes and the probes nulls every read.
    dropped = ids.clone()
    dropped[:, prefix - 1] = BOS
    erased = fast(normalized, q, dropped)[:, -entities:]
    assert not erased.count_nonzero() and fingerprint(m.bank) == frozen
    return dict(entities=entities, heads=h, distractors=gap, correct=correct, attempts=entities*h,
                targets=targets.tolist(), accuracy=correct / (entities*h), blank_probe_values=True,
                stored_frobenius=stored, active_vs_base=error(base, active), cleared_vs_base=0.0,
                bos_residual=0.0, frozen_bank_sha=frozen, base_unchanged=True,
                input_kind="controlled contextual vectors with the real frozen semantic query")


@torch.inference_mode()
def transactions(m):
    torch.manual_seed(982)
    frozen = fingerprint(m.bank)
    rows = []
    for dtype in (torch.float32, torch.bfloat16):
        m.cache_dtype = dtype
        maximum = leak = 0.0
        for n in (71, 133, 201):
            x = torch.randint(V, (1, n))
            resets = torch.rand(1, n) < 0.085
            resets[0, [0, 9, 61, 64, n - 4]] = True
            x[resets] = BOS
            x[:, -3:] = torch.tensor([71, 93, 18])
            full = m.make_cache()
            logits = m(x, cache=full)[0]
            tiled = m.make_cache()
            actual = torch.cat([m(t, cache=tiled)[0] for t in x.split([21, 43, n-65, 1], 1)], 1)
            maximum = max(maximum, error(logits, actual), cache_error(full, tiled))
            if dtype == torch.bfloat16:
                assert torch.equal(full.fast, tiled.fast)
            for pair in ((BOS, 35), (86, BOS), (78, 99)):
                tile = torch.tensor([pair])
                for keep in (0, 1, 2):
                    cache, expected = m.make_cache(), m.make_cache()
                    m.features(x, cache=cache)
                    prior = cache.fast.clone()
                    cache.begin(2)
                    m.features(tile, cache=cache)
                    assert torch.equal(prior, cache.fast)
                    candidates = cache.pending["fast"]
                    assert len(candidates) == 2 and all(r.dtype == dtype for r in candidates)
                    cache.finish(keep)
                    if not keep:
                        assert torch.equal(prior, cache.fast)
                    if keep and pair[keep - 1] == BOS:
                        assert not cache.fast.count_nonzero()
                    m.features(x, cache=expected)
                    for j in range(keep):
                        m.features(tile[:, j:j+1], cache=expected)
                    maximum = max(maximum, cache_error(cache, expected))
                    tail = torch.tensor([[14, 29]])
                    maximum = max(maximum, error(m(tail, cache=cache)[0], m(tail, cache=expected)[0]))
            # Check leakage after a real serial transition through a document boundary.
            a, b = m.make_cache(), m.make_cache()
            edited = x.clone()
            edited[:, :64] = (edited[:, :64] + 37) % V
            m.features(x[:, :64], cache=a)
            m.features(edited[:, :64], cache=b)
            assert not torch.equal(a.fast, b.fast)
            for pos in range(64, min(n, 70)):
                aa = m(x[:, pos:pos+1], cache=a)[0]
                bb = m(x[:, pos:pos+1], cache=b)[0]
                leak = max(leak, error(aa, bb), error(a.fast, b.fast))
                if pos == 64:
                    assert not a.fast.count_nonzero() and not b.fast.count_nonzero()
        assert maximum <= TOL and leak == 0.0, (dtype, maximum, leak)
        rows.append(dict(dtype=str(dtype), maximum=maximum, cross_bos=leak, layouts=3,
                         transactions=27, staged_immutable=True, committed_lengths=[0, 1, 2]))
    m.cache_dtype = torch.float32
    assert fingerprint(m.bank) == frozen
    return dict(cases=rows, maximum=max(r["maximum"] for r in rows), cross_bos=0.0,
                frozen_bank_unchanged=True)


def model_parity():
    """Swap only the delta recurrence and differentiate the complete tied objective."""
    from unittest.mock import patch

    m = seeded_model("E2").train()
    rows = []
    for t in (137, 1024):
        x, y = sample(1, t, 223)

        def backward():
            torch.manual_seed(8401)
            m.zero_grad(set_to_none=True)
            loss, info = m(x, y)
            loss.backward()
            grads = {k: v.grad.detach().clone() for k, v in m.named_parameters()}
            return loss.detach(), info["loss_parts"], grads

        tiled = backward()
        with patch("v11_fast.delta_wy", delta_serial):
            sequential = backward()
        gradients = {k: error(tiled[2][k], v) for k, v in sequential[2].items()}
        controls = {k: v for k, v in gradients.items() if k.startswith("fast.")}
        assert len(controls) == 3 and all(sequential[2][k].count_nonzero() == 4 for k in controls)
        row = dict(context=t, batch=1, tensors=len(gradients), loss=error(tiled[0], sequential[0]),
                   loss_parts=error(tiled[1], sequential[1]), gradient=max(gradients.values()),
                   control_gradients=controls)
        assert max(row["loss"], row["loss_parts"], row["gradient"]) <= TOL, row
        rows.append(row)
        del tiled, sequential
    return dict(cases=rows, maximum=max(max(r["loss"], r["loss_parts"], r["gradient"]) for r in rows))


def exact_dyadic():
    """Bit-exact WY and serial parity on exactly representable forward and adjoint data."""
    torch.manual_seed(3377)
    t = 9
    k = F.one_hot(torch.arange(t).remainder(3), 32).double()[None, :, None].repeat(1, 1, 4, 1)
    v = torch.randint(-4, 5, (1, t, 4, 64)).double() / 4
    alpha = torch.tensor([0.75, 0.875, 0.75, 0.875], dtype=torch.float64)
    beta = torch.tensor([0.50, 0.25, 0.25, 0.5], dtype=torch.float64)
    bos = torch.zeros(1, t, dtype=torch.bool)
    bos[0, 4] = True
    init = torch.randint(-4, 5, (1, 4, 32, 64)).double() / 4
    tensors = tuple(z.requires_grad_() for z in (k, v, alpha, beta, init))
    a = delta_serial(k, v, alpha, beta, bos, init)
    b = delta_wy(k, v, alpha, beta, bos, init, chunk_size=4)
    dy = tuple(torch.randint_like(z, -1, 2) for z in a)
    ga = torch.autograd.grad(a, tensors, dy)
    gb = torch.autograd.grad(b, tensors, dy)
    errors = [error(u, w) for u, w in zip((*a, *ga), (*b, *gb), strict=True)]
    assert max(errors) == 0.0
    assert all(t.abs().sum() > 0 for t in ga)
    return dict(exactly_representable=True, dtype="float64", chunk_size=4, length=t,
                output_max_abs=errors[0], carry_max_abs=errors[1], adjoint_max_abs=max(errors[2:]))
