"""Adversarial Sinkhorn, per-token depth routing and exact ablation accounting."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from audit_models import error, sample
from v8_frontier import SinkhornConnection, read_streams
from v8_contract import NAMES


def stochastic(p):
    assert p.dtype == torch.float32 and p.shape[-2:] == (4, 4)
    d = p.double()
    row = float((d.sum(-1)-1.).abs().amax())
    col = float((d.sum(-2)-1.).abs().amax())
    spectral = float(torch.linalg.svdvals(d).amax())
    assert p.isfinite().all() and p.min() >= 0.
    assert row < 1e-4 and col < 1e-4 and spectral <= 1.001, (row, col, spectral)
    return dict(samples=p.numel()//16, row_error=row, column_error=col, spectral_norm=spectral)


def sinkhorn_adversarial():
    """Enumerate all binary supports, including deficient and collapsed assignments."""
    rand = torch.Generator().manual_seed(249)
    indices = torch.arange(65536)[:, None]
    signs = (((indices >> torch.arange(16)) & 1).view(-1, 4, 4)*2-1).float()
    tiny = torch.randn(4096, 4, 4, generator=rand)
    scale = torch.logspace(-6., 6., 4096)[:, None, None]
    eye = torch.eye(4)
    collapsed = eye.clone()
    collapsed[:, 0] = 1.
    collapsed[:, 1:] = 0.
    examples = dict(random=tiny, log_uniform_scale=tiny*scale,
                    binary_supports=signs*1e6, bfloat16=(tiny*scale).bfloat16(),
                    degenerate=torch.stack((eye*1e4, -eye*1e4, collapsed*1e4,
                         collapsed.T*1e4, eye.roll(2, 1)*1e4, torch.zeros_like(eye),
                         torch.full_like(eye, torch.finfo(torch.float32).max),
                         torch.full_like(eye, torch.finfo(torch.float32).min))))
    details = {}
    for key, logits in examples.items():
        p = SinkhornConnection.matrix(logits)
        details[key] = stochastic(p)
        if key == "degenerate":
            assert (p[0].diag() > .99).all() and (p[5:] == .25).all()
    # Independent reference, in log space, including the final affine repair.
    z = (tiny*4.).requires_grad_()
    p = SinkhornConnection.matrix(z)
    logp = z.detach().double().clamp(-12., 12.)
    for _ in range(6):
        logp = logp - logp.logsumexp(-1, keepdim=True)
        logp = logp - logp.logsumexp(-2, keepdim=True)
    b = logp.exp()
    raw_error = float((b.sum(-1)-1.).abs().max())
    b = b + (1.-b.sum(-1, keepdim=True))/4.
    offset = (-b.amin((-1,-2), keepdim=True)).clamp_min(0.)
    ref = (b+offset)/(1.+4.*offset)
    drift = error(p, ref.float())
    assert drift < 2e-6
    probe = torch.randn(p.shape, generator=rand)
    g, = torch.autograd.grad((probe*p).sum(), z)
    assert g.isfinite().all() and g.norm() > 0.
    return dict(iterations=6, samples=sum(r["samples"] for r in details.values()),
                row_error=max(r["row_error"] for r in details.values()),
                column_error=max(r["column_error"] for r in details.values()),
                spectral_norm=max(r["spectral_norm"] for r in details.values()),
                raw_six_iteration_row_error=raw_error, repaired_log_reference_max=drift,
                gradient_norm=float(g.norm()), groups=details)


@torch.no_grad()
def hc4_checks(m):
    assert m.streams == 4
    rand = torch.Generator().manual_seed(761)
    x = torch.randn(2, 33, 4, m.c.d, generator=rand)
    delta = torch.randn(2, 33, m.c.d, generator=rand)
    matrices = []
    action = read_diff = pre_sum = 0.
    for block in m.layers:
        for unit in block.hc:
            assert isinstance(unit, SinkhornConnection)
            p, pre, post = unit.controls(x)
            h, controls = unit(x)
            assert pre.min() >= 0. and post.min() >= 0. and post.max() <= 2.
            pre_sum = max(pre_sum, float((pre.sum(-2)-1.).abs().max()))
            read_diff = max(read_diff, error(h, (pre.transpose(-1,-2) @ x).squeeze(-2)))
            actual = unit.write(x, controls, delta)
            expected = p @ x + post*delta.unsqueeze(-2)
            action = max(action, error(actual, expected))
            matrices.append(p)
    assert len(matrices) == 24 and max(pre_sum, action, read_diff) <= 2e-6
    return dict(modules=len(matrices), action_error=action, read_error=read_diff,
                pre_sum_error=pre_sum, **stochastic(torch.cat(matrices)))


@torch.inference_mode()
def mirror_checks(m):
    """Trace real encoder outputs, decoder inputs and the mixed V stored in every KV head."""
    assert m.unet
    m.eval()
    ids, _ = sample(1, 73, 653)
    state, inputs, vals = {}, {}, {}
    hooks = []
    for i, block in enumerate(m.layers):
        def save_output(module, args, pair, i=i):
            if pair[0].size(1) == ids.size(1):
                state[i] = pair[0]
        def save_input(module, args, i=i):
            if args[0].size(1) == ids.size(1):
                inputs[i] = args[0]
        def save_values(module, args, projection, i=i):
            if projection.size(1) == ids.size(1):
                vals[i] = projection.unflatten(-1, (2, m.c.kv, m.c.head))[:, :, 1].transpose(1, 2)
        hooks.append(block.register_forward_hook(save_output))
        hooks.append(block.kv.register_forward_hook(save_values))
        if i >= 6:
            hooks.append(m.depth[str(i)].register_forward_pre_hook(save_input))
    cache = m.make_cache()
    try:
        m.features(ids, cache=cache)
    finally:
        for hook in hooks:
            hook.remove()
    mirror = val = 0.
    for i in range(6, 12):
        j = 11-i
        expected = state[i-1] + state[j]*m.skip_gates[j].view(1, 1, m.streams, 1)
        mirror = max(mirror, error(read_streams(expected), inputs[i]))
        assert not torch.equal(read_streams(state[i-1]), inputs[i])
    assert mirror == 0. and torch.equal(vals[0], cache.kv[0, 1, ..., :ids.size(1), :])
    for i in range(1, 12):
        route = m.depth[str(i)]
        actual = cache.kv[i, 1, ..., :ids.size(1), :]
        signal = ((vals[i]-vals[0]).sum(-1)/math.sqrt(m.c.head)).tanh()
        alpha = (route.value_logits[:, None] + route.value_slope[:, None]*signal).sigmoid()
        assert (alpha > 0.).all() and (alpha < 1.).all() and (alpha.std(-1) > 0).all()
        w = alpha.unsqueeze(-1)
        expected = (1.-w)*vals[i] + w*vals[0]
        val = max(val, error(actual, expected))
    assert val < 1e-6
    return dict(mirrors=6, streams=m.streams, kv_gates=11*m.c.kv,
                mirror_error=mirror, value_cache_error=val, extra_kv_bytes=0)


@torch.no_grad()
def design_checks(m):
    v = m.variant
    assert m.name == NAMES[v] and m.k == 1 and m.canon and m.mhc
    assert m.unet == (v in (4, 5)) and m.relu2 == (v in (3, 5))
    assert m.streams == (4 if v in (2, 5) else 2) and m.gated == (v != 1)
    widths = ([1472]*10 + [1440]*2 if m.streams == 4
              else [1536]*8 + [1504, 1504, 1536 if v == 1 else 1504, 1504])
    pointwise = 0.
    x = torch.randn(2, 7, m.c.d, generator=torch.Generator().manual_seed(795))
    for base_width, block in zip(widths, m.layers, strict=True):
        assert len(block.canon) == 2 and len(block.hc) == 2
        assert (block.output_gate is not None) == m.gated
        assert block.c.ff == (3*base_width//2 if m.relu2 else base_width)
        assert block.up.weight.numel()+block.down.weight.numel() == 3*m.c.d*base_width
        z = F.linear(x, block.up.weight)
        if m.relu2:
            intermediate = torch.clamp_min(z, 0.)**2
        else:
            gate, value = z.chunk(2, -1)
            intermediate = F.silu(gate)*value
        pointwise = max(pointwise, error(block.mlp(x), F.linear(intermediate, block.down.weight)))
    assert pointwise == 0.
    if m.unet:
        assert all(g.count_nonzero() == 0 for g in m.skip_gates)
        assert all(r.value_slope.count_nonzero() == 0 for r in m.depth.values())
    return dict(streams=m.streams, gated=m.gated, relu2=m.relu2, unet=m.unet,
                mlp_error=pointwise, per_layer_iso_param=True, per_layer_iso_matrix_flops=True,
                initialized_zero=bool(m.unet))


def paired_costs(rows):
    assert len(rows) == 6 and all(row["params"] == 60_310_672 for row in rows)
    for k in ("flops_token", "matrix_plus_conv_token", "counted_inference", "counted_train_forward",
              "counted_train_total", "kv_all_bf16_bytes", "mtp_params"):
        assert len({row[k] for row in rows}) == 1, k
    for a, b in ((0, 3), (2, 5)):
        assert rows[a]["ffn_params"] == rows[b]["ffn_params"]
    assert rows[1]["gate_params"] == 0 and rows[1]["ffn_params"] - rows[0]["ffn_params"] == 49_152
    assert rows[2]["mhc_params"] - rows[0]["mhc_params"] == 1_081_344
    assert rows[0]["ffn_params"] - rows[2]["ffn_params"] == 1_081_344
    assert rows[4]["folded_gains"] == 56 and rows[5]["folded_gains"] == 68
    enhanced = [r["matrix_conv_and_stream_mac2_token"] for r in rows]
    upper = max(abs(n/enhanced[0]-1.) for n in enhanced)
    assert upper < .02
    return dict(exact_parameters=True, exact_main_matrix_flops=True, relu2_iso_width_pairs=[[0,3],[2,5]],
                max_change_with_stream_mac_pct=100.*upper)
