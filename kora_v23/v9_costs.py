"""Audit matrix products independently from pointwise work and from the optimizer."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from v9_core import BOS, V
from v9_optim import HIDDEN, muon_flops

VANILLA_FLOPS = 138_413_056
REFERENCE_PARAMS = 60_310_672
REFERENCE_FLOPS = 119_826_562
REFERENCE_WITH_CANON = 119_924_866


def count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad) if module is not None else 0


def storage(m):
    """Measure allocated storage. Count the tied draft parameters only once."""
    original = m.cache_dtype
    try:
        m.cache_dtype = torch.bfloat16
        cache = m.make_cache()
        drafts = [m.make_cache(draft=True) for _ in range(m.k)]
        main = cache.kv.untyped_storage().nbytes()
        pointer = cache.copy_kv.untyped_storage().nbytes() if cache.copy_kv is not None else 0
        mtp = sum(s.kv.untyped_storage().nbytes() for s in drafts)
        ring = cache.conv.untyped_storage().nbytes() if m.canon else 0
    finally:
        m.cache_dtype = original
    trunk = [p for name, p in m.named_parameters() if HIDDEN.fullmatch(name)]
    return dict(
        model=m.name,
        context=m.c.context,
        logical_layers=m.c.layers,
        params=count(m),
        main_params=count(m) - count(m.mtp),
        mtp_params=count(m.mtp),
        layer_params=count(m.layers) + count(m.depth),
        mtp_k=m.k,
        canon_params=sum(count(getattr(b, "canon", None)) for b in m.layers),
        gate_params=sum(count(getattr(b, "output_gate", None)) for b in m.layers),
        sink_params=sum(b.sink.numel() for b in m.layers if b.sink is not None),
        mhc_params=sum(count(getattr(b, "hc", None)) for b in m.layers),
        streams=m.streams,
        ffn="ReLU2" if m.relu2 else "SwiGLU",
        ffn_params=sum(count(b.up) + count(b.down) for b in m.layers),
        unet_params=count(m.skip_gates),
        value_intercepts=sum(r.value_logits.numel() for r in m.depth.values()),
        value_slopes=sum(r.value_slope.numel() for r in m.depth.values()) if m.unet else 0,
        folded_gains=sum(getattr(b.pre, "folded", 0) for b in m.layers),
        folded_ffn_gains=sum(getattr(b.post, "folded", 0) for b in m.layers),
        ffn_widths=" ".join(str(b.c.ff) for b in m.layers),
        bf16_weights_bytes=2 * count(m),
        kv_bf16_bytes=main,
        copy_kv_bf16_bytes=pointer,
        mtp_kv_bf16_bytes=mtp,
        kv_all_bf16_bytes=main + pointer + mtp,
        canon_fp32_bytes=ring,
        mhc_temporal_bytes=0,
        mhc_last_streams_fp32_bytes=m.streams * m.c.d * 4,
        unet_kv_bytes=0,
        bayes_fp32_bytes=0 if m.vanilla else 16,
        muon_flops_update=muon_flops(m),
        muon_matrices=len(trunk),
        muon_params=sum(p.numel() for p in trunk),
        normuon_state_bytes=4 * sum(p.size(0) for p in trunk) if m.normuon else 0,
        cautious_decay=m.cwd,
        base_anchor=m.anchor,
    )


def analytical(m):
    """Two FLOPs per MAC, dense square QK and AV as in the v6 math-SDPA convention."""
    c = m.c
    d, t = c.d, c.context
    block = 2 * d * d + 2 * d * c.kv * c.head + 2 * t * d
    matrices = 2 if m.relu2 else 3
    mac = sum(block + matrices * d * b.c.ff for b in m.layers)
    mac += d * V
    if not m.vanilla:
        mac += c.layers * 2 * m.streams * d * 4
        mac += len(c.static_layers) * (d + 2 * c.mem + 2 * c.mem * d)
        h, k, n, v = c.sem_heads, c.sem_key, c.sem_side, c.sem_value
        mac += len(c.readers) * (2 * h * k * d + 2 * h * k * n + h * n * 16 + h * v * d + d + h * v)
        mac += sum(2 * d * (1 + i // c.depth_stride) for i in range(1, c.layers))
        mac += 3 * d * 64 + 2 * t * 64 + d + 65
    draft = 2 * d * d + block + 3 * d * c.ff + d * V
    matrix = 2 * mac
    # The explicit four-tap stencil is pointwise to PyTorch's matrix counter.
    # Report the grouped convolution equivalent separately, never counted twice.
    conv = int(m.canon) * 2 * c.layers * 2 * d * 4
    draft_fwd = 2 * draft * m.k
    forward = matrix + draft_fwd
    # Both inputs of every matrix product require gradients. The memory-saving
    # CE tiles recompute every tied vocabulary projection once in backward.
    head = 2 * d * V
    # Supplemental work estimates expose the pointwise stream arithmetic
    # outside the archived matrix convention. These are MAC equivalents,
    # excluding nonlinearities, reductions for controls and normalization.
    n = m.streams
    stream = 2 * c.layers * 2 * d * (n * n + 2 * n)
    skip = 2 * (c.layers // 2) * n * d if m.unet else 0
    return dict(
        flops_token=matrix,
        canon_mac2_token=conv,
        matrix_plus_conv_token=matrix + conv,
        hc_mix_read_write_mac2_token=stream,
        skip_mac2_token=skip,
        matrix_conv_and_stream_mac2_token=matrix + conv + stream + skip,
        mtp_flops_token=draft_fwd,
        train_forward_flops_token=forward,
        main_train_matrix_token=3 * matrix + head,
        mtp_train_matrix_token=3 * draft_fwd + m.k * head,
        train_total_matrix_token=3 * forward + (m.k + 1) * head,
        ce_recompute_matrix_token=(m.k + 1) * head,
    )


def cost_row(m):
    row = {**storage(m), **analytical(m)}
    for key, base in (
        ("params", REFERENCE_PARAMS),
        ("flops_token", REFERENCE_FLOPS),
        ("matrix_plus_conv_token", REFERENCE_WITH_CANON),
    ):
        row[key + "_vs_C0_pct"] = round(100 * (row[key] / base - 1.0), 7)
    expected = dict(
        params=REFERENCE_PARAMS,
        main_params=56_637_968,
        mtp_params=3_672_704,
        flops_token=VANILLA_FLOPS if m.vanilla else REFERENCE_FLOPS,
        matrix_plus_conv_token=VANILLA_FLOPS if m.vanilla else REFERENCE_WITH_CANON,
        kv_bf16_bytes=12 * 1024**2,
        mtp_kv_bf16_bytes=1024**2,
        muon_matrices=60,
        kv_all_bf16_bytes=13_631_488 if m.vanilla else 13_893_632,
        gate_params=0,
        sink_params=96 if m.has_sink else 0,
        folded_ffn_gains=496 if m.vanilla else 0,
        folded_gains=row["unet_params"] + row["value_slopes"] + row["sink_params"],
        mtp_flops_token=26_214_400,
        train_total_matrix_token=527_436_800 if m.vanilla else 471_677_318,
    )
    for key, value in expected.items():
        if row[key] != value:
            raise AssertionError((m.name, key, row[key], value))
    return row


def measure_cost(m):
    """Count all main, auxiliary and rematerialized products at full context, B=1."""
    if m.emb.weight.device.type != "cpu":
        raise ValueError("use CPU for the release counter")
    row = cost_row(m)
    t = m.c.context
    x = torch.arange(t)[None, :] % V
    x[0, ::217] = BOS
    y = torch.arange(1, t + 1)[None, :] % V
    was_training = m.training
    m.zero_grad(set_to_none=True)
    try:
        with sdpa_kernel(SDPBackend.MATH):
            with torch.no_grad(), FlopCounterMode(display=False) as counter:
                m.eval()(x)
                inference = counter.get_total_flops()
            with FlopCounterMode(display=False) as counter:
                loss, _ = m.train()(x, y)
                forward = counter.get_total_flops()
                loss.backward()
                total = counter.get_total_flops()
        for recorded, key in (
            (inference, "flops_token"),
            (forward, "train_forward_flops_token"),
            (total, "train_total_matrix_token"),
        ):
            if recorded != t * row[key]:
                raise AssertionError((m.name, key, recorded, t * row[key]))
        row.update(
            counter_context=t,
            counted_inference=inference // t,
            counted_train_forward=forward // t,
            counted_train_total=total // t,
            counted_backward=(total - forward) // t,
            counter="FlopCounterMode",
        )
        return row
    finally:
        m.zero_grad(set_to_none=True)
        m.train(was_training)


def write_csv(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
