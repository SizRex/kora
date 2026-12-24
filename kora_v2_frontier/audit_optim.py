"""Independent optimizer oracles, measured state and cold-start rate calibration."""
from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F

from audit_models import DEVICE, error, sample, seeded_model
from v10_optim import (ADAM_PEAK, MUON_PEAK, REPORT_GAMMA, SINK_GAMMA,
                       BalancedNesterov, Muon, balance_direction, block_polar,
                       cautious_source, optimizer, polar5)


def rms(x):
    return float(x.detach().double().square().mean().sqrt())


@torch.no_grad()
def headwise():
    """Compare shape-batched Q/K/V with explicit polar5 calls on each independent slice."""
    torch.manual_seed(3226)
    report = {}
    m = seeded_model("D2")
    opt = optimizer(m, DEVICE)
    groups = {g["split"]: g for g in opt.muon.param_groups if g["split"]}
    assert len(groups) == 2
    for name, split, sizes in (
        ("q", ((8, 64, 512),), [64] * 8),
        ("kv", ((4, 64, 512), (1, 256, 512)), [64] * 4 + [256]),
    ):
        group = groups[split]
        assert group["params"] == [getattr(layer, name).weight for layer in m.layers]
        assert group["normuon"] and group["cwd"] and group["lr"] == 0.02
        ps = [torch.nn.Parameter(p.detach().clone()) for p in group["params"][:2]]
        muon = Muon([dict(group, params=ps)])
        ema = torch.zeros(2, 512, 1)
        moment = torch.zeros(2, 512, 512)
        maxima = dict(direction=0.0, ema=0.0, weight=0.0, polar_norm_relative=0.0)
        aligned = total = 0
        for index in range(3):
            previous = torch.stack(ps)
            g = torch.randn_like(previous)
            g[:, :64] *= 0.04
            if index == 0:
                g[1, 64:128].zero_()
            for p, grad in zip(ps, g.unbind(), strict=True):
                p.grad = grad
            moment.lerp_(g, 1.0 - 0.95)
            look = torch.lerp(g, moment, 0.95)
            saved = ema.clone()
            direction = block_polar(look, ema, split)
            expected = []
            for matrix, state in zip(look, saved, strict=True):
                pieces = []
                for head, old in zip(matrix.split(sizes), state.split(sizes), strict=True):
                    polar = polar5(head).double()
                    local = 0.95 * old.double() + 0.05 * polar.square().mean(-1, keepdim=True)
                    raw = polar / (local.sqrt() + 1e-8)
                    corrected = raw * (polar.norm() / raw.norm().clamp_min(1e-30))
                    pieces.append(corrected)
                expected.append(torch.cat(pieces))
            direct = torch.stack(expected)
            maxima["direction"] = max(maxima["direction"], error(direction.double(), direct))
            for active, target in zip(direction.double().split(sizes, 1), direct.split(sizes, 1), strict=True):
                rel = ((active.norm(dim=(1, 2)) - target.norm(dim=(1, 2))).abs()
                       / target.norm(dim=(1, 2)).clamp_min(1e-20))
                maxima["polar_norm_relative"] = max(maxima["polar_norm_relative"], float(rel.max()))
            mask = ((previous > 0) & (direction > 0)) | ((previous < 0) & (direction < 0))
            assert torch.equal(cautious_source(previous, direction), previous * mask)
            wanted = previous.double() - 0.02 * direct - 0.02 * 0.03 * previous.double() * mask
            muon.step()
            states = torch.stack([muon.state[p]["row_ema"] for p in ps])
            maxima["ema"] = max(maxima["ema"], error(ema, states))
            maxima["weight"] = max(maxima["weight"], error(torch.stack(ps).double(), wanted))
            total += mask.numel()
            aligned += int(mask.sum())
            if index == 1:
                checkpoint = copy.deepcopy(muon.state_dict())
                ps = [torch.nn.Parameter(p.clone()) for p in ps]
                muon = Muon([dict(group, params=ps)])
                muon.load_state_dict(checkpoint)
        # Changing a single query/key cannot rotate any other key or V.
        altered = look.clone()
        altered[:, :64].normal_()
        other = block_polar(altered, saved.clone(), split)
        assert not torch.equal(other[:, :64], direction[:, :64])
        assert torch.equal(other[:, 64:], direction[:, 64:])
        assert 0 < aligned < total and max(maxima.values()) <= 1e-6, maxima
        report[name] = dict(pieces=sizes, maximum=maxima, mask_coordinates=total, decayed=aligned,
                            unaligned=total-aligned, cross_head_error=0.0, checkpoint=True)
    return report


def literal_balance(update):
    """Literal double-precision iteration. Keep a single visibility mask."""
    u = update.double().clone()
    magnitude = u.square().sum(1).sqrt()
    active = magnitude > (1e-3 * magnitude.mean())
    u[~active] = 0.0
    for i in range(1, 12):
        axis = 1 if i % 2 else 0
        u /= u.square().sum(axis, True).sqrt() + 1e-20
    return math.sqrt(u.shape[1]) * u, active


@torch.no_grad()
def algorithm_one():
    torch.manual_seed(727)
    # A balanced sign matrix gives an exact independent RMS target.
    signs = torch.sign(torch.randn(256, 64))
    scales = torch.linspace(0.5, 1.5, 256)[:, None] * torch.linspace(0.5, 1.5, 64)
    g = signs * scales
    g[0] = 0
    g[1] *= 1e-6
    u = balance_direction(g)
    ref, active = literal_balance(g)
    assert not u[:2].count_nonzero() and active.sum() == 254
    row_error = float((u[active].double().square().mean(-1).sqrt() - 1).abs().amax())
    col_error = float((u[active].double().square().mean(0).sqrt() - 1).abs().amax())
    assert max(row_error, col_error, error(u.double(), ref)) <= 1e-6
    closed = balance_direction(torch.tensor([[1.0], [1999.0]]))
    assert closed[0].item() == 0.0 and closed[1].item() == 1.0
    assert not balance_direction(torch.zeros_like(g)).count_nonzero()
    for bad in (0, 2, 12, -1):
        try:
            balance_direction(g, steps=bad)
        except ValueError:
            continue
        raise AssertionError("invalid number of balancing rounds")
    p = torch.nn.Parameter(torch.randn(257, 64) * 0.02)
    make = lambda q: BalancedNesterov([dict(params=[q], lr=ADAM_PEAK)])
    opt = make(p)
    moment = torch.zeros_like(p, dtype=torch.float64)
    peak = state_error = 0.0
    for step in range(5):
        old = p.detach().clone()
        p.grad = torch.randn_like(p)
        p.grad[:5].zero_()
        p.grad[5] *= 1e-6
        moment = 0.95 * moment + 0.05 * p.grad.double()
        direction, keep = literal_balance(0.95 * moment + 0.05 * p.grad.double())
        expected = old.double() - (SINK_GAMMA * ADAM_PEAK) * direction
        opt.step()
        assert torch.equal(old[~keep], p[~keep])
        assert set(opt.state[p]) == {"step", "momentum_buffer"}
        peak = max(peak, error(p.double(), expected))
        state_error = max(state_error, error(opt.state[p]["momentum_buffer"].double(), moment))
        if step == 2:
            snapshot = copy.deepcopy(opt.state_dict())
            p = torch.nn.Parameter(p.clone())
            opt = make(p)
            opt.load_state_dict(snapshot)
    assert max(peak, state_error) < 1e-6
    assert opt.state[p]["step"] == 5
    # The exact same gradient, with only the LR multiplier changed.
    a, b = [torch.nn.Parameter(torch.zeros_like(g)) for _ in range(2)]
    a.grad = b.grad = g
    twinned = BalancedNesterov([dict(params=[a], lr=ADAM_PEAK), dict(params=[b], lr=5*ADAM_PEAK)])
    twinned.step()
    multiple = rms(b) / rms(a)
    assert abs(multiple - 5) <= 1e-6 and error(b, 5*a) < 1e-8
    return dict(beta=0.95, K=11, eps=1e-20, tau=1e-3, decay=0.0, masked_rows=2,
                boundary_inclusive=True, zero_matrix=True, row_rms_error=row_error,
                column_rms_error=col_error, oracle_error=error(u.double(), ref),
                multistep_max=peak, momentum_max=state_error, resumed=True,
                identical_gradient_engram_ratio=multiple)


def split_gradients(m, x, y):
    """Detach only the lookup leaf for one replay, preserving all forward values."""
    leaf = m.emb.weight.detach().clone().requires_grad_()
    def untie(module, args, output):
        return F.embedding(args[0], leaf)

    handle = m.emb.register_forward_hook(untie)
    try:
        torch.manual_seed(8401)
        split_loss, _ = m(x, y)
        lookup, head = torch.autograd.grad(split_loss, (leaf, m.emb.weight))
    finally:
        handle.remove()
    torch.manual_seed(8401)
    loss, _ = m(x, y)
    assert torch.equal(loss, split_loss)
    loss.backward()
    tied = m.emb.weight.grad
    assert not head[-1].count_nonzero()
    drift = error(lookup + head, tied)
    assert drift < 1e-6
    grad_norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    factor = min(1.0, 1.0 / (float(grad_norm) + 1e-6))
    return dict(vocab_emb=lookup * factor, lm_head=head[:-1] * factor, tied_vocab=tied,
                bigram=m.memory.tables[0].weight.grad, trigram=m.memory.tables[1].weight.grad), dict(
                    recombined_max=drift, preclip_norm=float(grad_norm), clip=factor,
                    loss=float(loss.detach()), input_only_bos=True, one_physical_update=True)


@torch.no_grad()
def compare_step(weight, grad, mult):
    """Measure actual parameter differences with identical gradients, LR schedule and epsilon."""
    lr = ADAM_PEAK * mult
    ref = torch.nn.Parameter(weight.detach().clone())
    test = torch.nn.Parameter(weight.detach().clone())
    ref.grad = test.grad = grad
    adam = torch.optim.AdamW([ref], lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0)
    balanced = BalancedNesterov([dict(params=[test], lr=lr)])
    adam.step()
    balanced.step()
    da, ds = weight - ref, weight - test
    direction = balance_direction(torch.lerp(grad, grad * 0.05, 0.95))
    active = direction.abs().sum(1) > 0
    assert active.any() and torch.equal(test[~active], weight[~active])
    ri = rms(direction)
    desired = rms(da) / (lr * ri)
    ratio = rms(ds) / rms(da)
    # Accumulation uses real FP32 master parameters, including sub-ULP differences.
    assert abs(rms(ds[active]) / (SINK_GAMMA * lr) - 1) < 1e-5
    assert abs(ratio - 1) < 0.025, ratio
    assert error(ds, direction * (lr * SINK_GAMMA)) < 1e-6
    state = balanced.state[test]
    one = state["momentum_buffer"].untyped_storage().nbytes()
    two = sum(adam.state[ref][key].untyped_storage().nbytes() for key in ("exp_avg", "exp_avg_sq"))
    assert one * 2 == two == 8 * weight.numel()
    live = direction[active].double()
    return dict(rows=len(weight), active_rows=int(active.sum()), lr=lr, multiplier=mult,
                unit_row_max_error=float((live.square().mean(1).sqrt() - 1).abs().amax()),
                column_rms_max_error=float((live.square().mean(0).sqrt() - 1).abs().amax()),
                adamw_step_rms=rms(da), balanced_step_rms=rms(ds), adamw_active_rms=rms(da[active]),
                balanced_active_rms=rms(ds[active]), balanced_to_adamw=ratio,
                gamma_for_exact_global_rms=desired, ratio_018_adam=REPORT_GAMMA / desired,
                ratio_018_muon=REPORT_GAMMA * (MUON_PEAK / ADAM_PEAK) / desired,
                one_buffer_bytes=one, adam_moment_bytes=two)


def calibration():
    m = seeded_model("D2").train()
    x, y = sample(1, 1024, 812)
    gradients, provenance = split_gradients(m, x, y)
    weights = dict(vocab_emb=m.emb.weight, lm_head=m.emb.weight[:-1], tied_vocab=m.emb.weight,
                   bigram=m.memory.tables[0].weight, trigram=m.memory.tables[1].weight)
    actual = optimizer(m, DEVICE)
    groups = actual.sinkhorn.param_groups
    assert [g["mult"] for g in groups] == [1, 5]
    assert [g["params"] for g in groups] == [[weights["tied_vocab"]], [weights["bigram"], weights["trigram"]]]
    assert all(g["lr"] == g["mult"] * ADAM_PEAK and g["gamma"] == SINK_GAMMA for g in groups)
    assert all(g["weight_decay"] == 0.0 and g["momentum"] == 0.95 for g in groups)
    table = {k: compare_step(weights[k], grad, 5 if k in ("bigram", "trigram") else 1)
             for k, grad in gradients.items()}
    owned = ("tied_vocab", "bigram", "trigram")
    factors = [table[k]["gamma_for_exact_global_rms"] for k in owned]
    # Minimize the maximum absolute relative error on physical tensors.
    gamma = 2 * min(factors) * max(factors) / (min(factors) + max(factors))
    assert round(gamma, 2) == SINK_GAMMA
    saved = sum(table[k]["one_buffer_bytes"] for k in owned)
    assert saved == 67_110_912
    # Re-run the actual production group step to test single ownership of the tied head.
    before = {k: weights[k].detach().clone() for k in owned}
    actual.sinkhorn.step()
    for k in owned:
        assert abs(rms(weights[k] - before[k]) / table[k]["balanced_step_rms"] - 1) < 1e-7
    return dict(seed=4829, sample_seed=812, dropout_seed=8401, context=1024, batch=1,
                step=1, reference="AdamW beta=(0.9,0.95), eps=1e-8, no decay",
                scope="cold-start peak, common minimax factor rounded to two decimals",
                adam_peak=ADAM_PEAK, muon_peak=MUON_PEAK, report_gamma=REPORT_GAMMA,
                minimax_gamma=gamma, gamma=SINK_GAMMA, effective_peak=SINK_GAMMA * ADAM_PEAK,
                engram_peak=5*SINK_GAMMA*ADAM_PEAK, measurements=table, gradients=provenance,
                physical=owned, optimizer_saved_bytes=saved, physical_fraction=saved / (4 * 60310672),
                physical_moment_reduction=0.5)


def trajectory():
    """Replay D2 gradients through a separate AdamW reference with its own moments.

    This independent run is excluded from throughput. Its shadow weights never
    participate in the forward pass. A fixed correction cannot make different
    optimizers agree at every time or sparsity level.
    """
    from audit_models import SyntheticSchedule
    from pilot_v10_kora_v3 import schedule_factor, training_graph, update
    from v10_core import masks

    m = seeded_model("D2").train()
    schedule = SyntheticSchedule(m.c.context)
    step = training_graph(m)
    real = optimizer(m, DEVICE)
    owned = dict(tied_vocab=m.emb.weight, bigram=m.memory.tables[0].weight, trigram=m.memory.tables[1].weight)
    shadow = {k: torch.nn.Parameter(p.detach().clone()) for k, p in owned.items()}
    oracle = torch.optim.AdamW(
        [dict(params=[p], mult=1 if key == "tied_vocab" else 5) for key, p in shadow.items()],
        lr=ADAM_PEAK, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0
    )
    torch.manual_seed(8401)
    rows = []
    for i in range(schedule.steps):
        x, y = schedule.get(i, DEVICE)
        real.zero_grad()
        peak = ADAM_PEAK * schedule_factor(i + 1, schedule.steps)
        for group in real.param_groups + oracle.param_groups:
            group["lr"] = peak * group["mult"]
        loss, slots, _ = step(x, y, masks(x, None, False))
        old = {key: p.detach().clone() for key, p in owned.items()}
        prior = {key: p.detach().clone() for key, p in shadow.items()}
        update(m, real, loss, slots, y, DEVICE)
        for key, p in owned.items():
            shadow[key].grad = p.grad
        oracle.step()
        r = {}
        with torch.no_grad():
            for key, p in owned.items():
                adam = rms(prior[key] - shadow[key])
                sink = rms(old[key] - p)
                assert 0.0 < adam < math.inf and 0.0 < sink < math.inf
                changed = (p != old[key]).any(-1)
                nonzero = p.grad.abs().sum(-1) > 0
                expected = SINK_GAMMA * peak * (1 if key == "tied_vocab" else 5)
                measured = rms((old[key] - p)[changed])
                assert abs(measured / expected - 1) < 1e-5
                r[key] = dict(adamw_rms=adam, balanced_rms=sink, ratio=sink/adam, lr_target=expected,
                              active_rms=measured, gradients=int(nonzero.sum()), updated=int(changed.sum()))
        rows.append(dict(step=i + 1, scheduled_base=peak, loss=float(loss.detach()), groups=r))
    return dict(steps=schedule.steps, schedule_sha=schedule.sha256, rows=rows,
                scope="D2 gradients, separate counterfactual AdamW moments, excluded from timing",
                constant_gamma=SINK_GAMMA, ratio_definition="global balanced step RMS / global AdamW step RMS")


def dense_trajectory(train_ids):
    """An independent, denser stress test with twelve generated BPE lanes.

    Accumulate twelve single-window objectives, then clip once. This bounds
    CPU RAM and gives every lane equal weight. It is a calibration stress
    test, not the batched GPU throughput protocol.
    """
    import v10_data as data
    from pilot_v10_kora_v3 import schedule_factor, training_graph
    from v10_core import masks, commit_readers

    m = seeded_model("D2").train()
    schedule = data.PackedSchedule(train_ids, batch=12, seed=4829)
    steps = 12
    assert schedule.steps > steps
    run = training_graph(m)
    real = optimizer(m, DEVICE)
    owned = dict(tied_vocab=m.emb.weight, bigram=m.memory.tables[0].weight, trigram=m.memory.tables[1].weight)
    shadow = {k: torch.nn.Parameter(p.detach().clone()) for k, p in owned.items()}
    oracle = torch.optim.AdamW(
        [dict(params=[p], mult=1 if key == "tied_vocab" else 5) for key, p in shadow.items()],
        lr=ADAM_PEAK, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0
    )
    torch.manual_seed(8401)
    records = []
    for i in range(steps):
        real.zero_grad()
        x, y = schedule.get(i, DEVICE)
        assert x.shape == (12, 1024) and (y >= 0).all()
        peak = ADAM_PEAK * schedule_factor(i + 1, steps)
        for group in real.param_groups + oracle.param_groups:
            group["lr"] = peak * group["mult"]
        aggregate = {key: [] for key in m.semantic}
        losses = []
        for lane in range(len(x)):
            xb, yb = x[lane:lane+1], y[lane:lane+1]
            loss, slots, counters = run(xb, yb, masks(xb, None, False))
            (loss / len(x)).backward()
            losses.append(float(loss.detach()))
            for key, ids in slots.items():
                aggregate[key].append(ids)
            del loss, slots, counters
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        old = {key: p.detach().clone() for key, p in owned.items()}
        prior = {key: p.detach().clone() for key, p in shadow.items()}
        for key, p in owned.items():
            shadow[key].grad = p.grad
        real.step()
        oracle.step()
        commit_readers(m.semantic, {k: torch.cat(parts) for k, parts in aggregate.items()}, y >= 0, True)
        row = {}
        with torch.no_grad():
            for key, p in owned.items():
                adam, change = rms(prior[key] - shadow[key]), old[key] - p
                sink = rms(change)
                changed = change.abs().sum(1) > 0
                expected = SINK_GAMMA * peak * (1 if key == "tied_vocab" else 5)
                measured = rms(change[changed])
                assert 0 < adam < math.inf and abs(measured / expected - 1) < 1e-5
                if i == 0:
                    assert abs(sink / adam - 1) < 0.025
                row[key] = dict(adamw_rms=adam, balanced_rms=sink, ratio=sink/adam, lr_target=expected,
                                active_rms=measured, gradients=int((p.grad.abs().sum(1) > 0).sum()),
                                updated=int(changed.sum()))
        records.append(dict(step=i + 1, scheduled_base=peak, loss=sum(losses) / len(losses),
                            preclip_norm=float(norm), groups=row))
        if i in (0, 3, 7, 11):
            print("Packed calibration step", i + 1, "of", steps, flush=True)
    return dict(steps=steps, schedule_sha=schedule.sha256, rows=records, seed=4829,
                context=1024, lanes=12, microbatch=1, targets=steps * 12 * 1024, constant_gamma=SINK_GAMMA,
                scope="Generated BPE, average of 12 single-lane losses, one clipping operation per step",
                ratio_definition="global balanced step RMS / global AdamW step RMS")


def plot_calibration(folder, single, packed):
    """Show the measured cold and late step sizes without implying model quality."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    items = (("tied_vocab", "Tied vocabulary"), ("bigram", "Bigram"), ("trigram", "Trigram"))
    files = []
    for dark in (False, True):
        bg, ink, mute, grid = (("#0d1117", "#edf3fa", "#a4b1c2", "#303a48") if dark else
                               ("#ffffff", "#142238", "#526277", "#d8dfe8"))
        vocab, memory = ("#88b6ff", "#ffae65") if dark else ("#265cba", "#ab4704")
        fig = Figure(figsize=(15, 8.4375), dpi=144, facecolor=bg)
        FigureCanvasAgg(fig)

        def label(x, y, text, size, color=ink, bold=False, align="left"):
            fig.text(x, y, text, fontsize=size, ha=align, va="center", color=color,
                     weight="bold" if bold else "normal")

        def rule(y):
            fig.add_artist(Line2D([0.045, 0.955], [y, y], transform=fig.transFigure, color=grid, lw=0.9))

        label(0.045, 0.945, "KORA    /    3.0       /       STEP 15", 11, vocab, True)
        label(0.955, 0.945, "SYNTHETIC CPU AUDIT     /     D2", 10, mute, True, "right")
        label(0.045, 0.87, "Optimizer step size", 25, bold=True)
        label(0.045, 0.801, "Balanced momentum / AdamW, measured on the same clipped gradients. "
              "A ratio of 1.0 means equal update RMS.", 12, mute)
        label(0.955, 0.87, "Fixed gamma 0.98     /     Static Engram 5x", 12, vocab, True, "right")
        for j, (title, evidence) in enumerate((
            ("Single window", single), ("Twelve packed lanes", packed)
        )):
            left = (0.084, 0.565)[j]
            width = 0.376
            rows = evidence["rows"]
            xs = [row["step"] for row in rows]
            ax = fig.add_axes([left, 0.345, width, 0.328], facecolor=bg)
            label(left, 0.723, title, 13, bold=True)
            label(left + width, 0.723, ("1,024" if not j else "12,288") + " targets per step",
                  10.5, mute, align="right")
            ax.set_xlim(0.65, 12.35)
            ax.set_ylim(0.65, 4.07)
            ax.yaxis.set_major_locator(MultipleLocator(1))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}x"))
            ax.set_xticks([1, 2, 4, 6, 8, 10, 12])
            ax.grid(axis="y", color=grid, linewidth=0.8)
            ax.axhline(1.0, ls="--", color=mute, lw=1.0)
            ax.tick_params(axis="both", colors=mute, labelsize=10, length=0, pad=6)
            ax.set_xlabel("Optimizer step", fontsize=10.4, color=mute, labelpad=8)
            for edge in ax.spines.values():
                edge.set_visible(False)

            def ratios(key):
                return [r["groups"][key]["ratio"] for r in rows]

            bi, tri = ratios("bigram"), ratios("trigram")
            average = [(a + b) / 2 for a, b in zip(bi, tri, strict=True)]
            ax.fill_between(xs, bi, tri, color=memory, alpha=0.35)
            ax.plot(xs, average, color=memory, lw=2.2, marker="s", ms=4.8)
            ax.plot(xs, ratios("tied_vocab"), color=vocab, lw=2.2, marker="o", ms=5.0)
            label(left, 0.213, "Step 1 to 12", 10.2, mute, True)
            for i, (key, title) in enumerate(items):
                left_col = left + (0.0, 0.155, 0.278)[i]
                a = ratios(key)
                color = vocab if i == 0 else memory
                label(left_col, 0.174, title, 10.5, color, True)
                label(left_col, 0.134, f"{a[0]:.3f}x to {a[-1]:.3f}x", 10.3)
        rule(0.098)
        label(0.045, 0.055, "Squares show the mean of both static tables. "
              "Fixed scaling matches the first step. Later ratios depend on moment history.", 10.5, mute)
        name = "v10_calibration" + ("_dark" if dark else "") + ".png"
        fig.savefig(folder / name, dpi=144, facecolor=bg, metadata={"Software": "Kora v3"})
        fig.clear()
        files.append(name)
    return files
