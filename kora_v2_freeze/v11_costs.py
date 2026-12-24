"""Audit matrix products independently from pointwise work and from the optimizer."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from v11_contract import EXPECTED, EXPERTS, TOP_K, widths
from v11_core import BOS, V
from v11_optim import muon_flops, muon_matrix, logical_shapes
from v11_fast import CHUNK

REFERENCE_PARAMS = 107_496_592
REFERENCE_FLOPS = 119_826_562
REFERENCE_WITH_CANON = 119_924_866


def count(module):
    return sum(p.numel() for p in module.parameters()) if module is not None else 0


def storage(m):
    """Measure allocated storage. Count the tied draft parameters only once."""
    original = m.cache_dtype
    try:
        m.cache_dtype = torch.bfloat16
        cache = m.make_cache()
        drafts = [m.make_cache(draft=True) for _ in range(m.k)]
        main = cache.kv.untyped_storage().nbytes()
        local = sum(cache.layers[i].nbytes for i in m.local_layers)
        assert main == sum(x.nbytes for x in cache.layers)
        fast = cache.fast.untyped_storage().nbytes() if cache.fast is not None else 0
        pointer = cache.copy_kv.untyped_storage().nbytes()
        mtp = sum(s.kv.untyped_storage().nbytes() for s in drafts)
        ring = cache.conv.untyped_storage().nbytes() if m.canon else 0
    finally:
        m.cache_dtype = original
    expert_params = sum(count(m.layers[i].experts) for i in m.sites)
    router_params = sum(count(m.layers[i].experts.router) for i in m.sites)
    inactive = (expert_params - router_params) * (EXPERTS - TOP_K) // EXPERTS
    matrices = [(name, p) for name, p in m.named_parameters() if muon_matrix(name, p)]
    logical = sum(n for name, p in matrices for n, _, _ in logical_shapes(m, name, p))
    muon = sum(p.numel() for _, p in matrices)
    row_bytes = 4 * sum(p.numel() // p.size(-1) for _, p in matrices) if m.normuon else 0
    balanced = count(m.emb) + count(m.memory.tables) if m.balanced else 0
    return dict(
        model=m.name,
        partial_rope=m.partial,
        global_layers=" ".join(str(i) for i in range(m.c.layers) if i not in m.local_layers),
        local_layers=" ".join(map(str, m.local_layers)),
        local_window=m.window or 0,
        fast_params=count(m.fast),
        folded_ffn_gains=sum(getattr(b.post, "folded", 0) for b in m.layers),
        fast_bf16_bytes=fast,
        fast_fp32_bytes=2 * fast,
        fast_bf16_verifier_scratch_bytes=2 * fast,
        local_verifier_bf16_scratch_bytes=len(m.local_layers) * (1 + m.k) * 2 * m.c.kv * m.c.head * 2,
        kv_global_bf16_bytes=main-local,
        kv_local_bf16_bytes=local,
        kv_all_bf16_mib=(main + pointer + mtp) / 2**20,
        kv_saved_vs_E0_bf16_bytes=13_893_632 - main - pointer - mtp,
        kv_plus_fast_bf16_bytes=main + pointer + mtp + fast,
        normuon_state_bytes=row_bytes,
        polar_matrices=logical,
        muon_params=muon,
        headwise_qk=m.balanced,
        balanced_params=balanced,
        balanced_fp32_state_bytes=4 * balanced,
        optimizer_moment_bytes=4 * (2 * count(m) - muon - balanced) + row_bytes,
        cautious_decay=m.cwd,
        context=m.c.context,
        logical_layers=m.c.layers,
        params=count(m),
        active_params=count(m) - inactive,
        main_params=count(m) - count(m.mtp),
        mtp_params=count(m.mtp),
        layer_params=count(m.layers) + count(m.depth),
        mtp_k=m.k,
        canon_params=sum(count(b.canon) for b in m.layers),
        gate_params=sum(count(b.output_gate) for b in m.layers),
        mhc_params=sum(count(b.hc) for b in m.layers),
        streams=m.streams,
        ffn="MoE ReLU2" if m.sites else "ReLU2",
        routed_sites=len(m.sites),
        routed_width=m.routed_width,
        experts=EXPERTS if m.sites else 0,
        top_k=TOP_K if m.sites else 0,
        router_params=router_params,
        expert_params=expert_params - router_params,
        inactive_params=inactive,
        main_active_params=count(m) - count(m.mtp) - inactive,
        balance_fp32_bytes=len(m.sites) * EXPERTS * 2 * 4,
        ffn_params=sum(count(b.up) + count(b.down) for b in m.layers) + expert_params,
        value_intercepts=sum(r.value_logits.numel() for r in m.depth.values()),
        folded_gains=sum(getattr(b.pre, "folded", 0) for b in m.layers),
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
        bayes_fp32_bytes=16,
        muon_flops_update=muon_flops(m),
    )


def analytical(m):
    """Two FLOPs per MAC, dense square QK and AV as in the v6 math-SDPA convention."""
    c = m.c
    d, t = c.d, c.context
    block = 2 * d * d + 2 * d * c.kv * c.head + 2 * t * d
    matrices = 2 if m.relu2 else 3
    mac = sum(block + matrices * d * b.c.ff for b in m.layers)
    mac += len(m.sites) * d * (2 * TOP_K * m.routed_width + EXPERTS)
    inactive = len(m.sites) * 2 * d * (EXPERTS - TOP_K) * m.routed_width
    router_outputs = 4 if m.streams == 2 else 24
    mac += c.layers * (d * c.heads * int(m.gated) + 2 * m.streams * d * router_outputs)
    mac += d * V + len(c.static_layers) * (d + 2 * c.mem + 2 * c.mem * d)
    h, k, n, v = c.sem_heads, c.sem_key, c.sem_side, c.sem_value
    mac += len(c.readers) * (2 * h * k * d + 2 * h * k * n + h * n * 16 + h * v * d + d + h * v)
    mac += sum(2 * d * (1 + i // c.depth_stride) for i in range(1, c.layers))
    mac += 3 * d * 64 + 2 * t * 64 + d + 65
    draft = 2 * d * d + block + 3 * d * c.ff + d * V
    wy = wy_train = solve = 0
    if m.fast is not None:
        w = CHUNK
        if t % w or t <= w:
            raise ValueError("the audited FLOP convention requires multiple full tiles")
        # Gram, end transform, carry, lower read times [Y W], prefix read.
        wy = 2 * h * (w * k + k * (k + v) + k * k * v // w + w * (k + v) + k * v)
        # Backprop through solve emits a dense L gradient. The unused last
        # carry and constant incoming zero remove three carry products.
        wy_train = 3 * wy + 2 * h * w * (k + v) - 6 * h * k * k * v // t
        # Unit-diagonal triangular substitution is outside FlopCounterMode.
        solve = h * (w - 1) * (k + v)
    matrix = 2 * mac + wy
    adjustment = wy_train - 3 * wy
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
    # The math SDPA oracle bills the dense square even when masked. Also
    # report T x W and exact legal QK/AV products for one document. Neither
    # predicts a particular physical kernel's tile rounding or runtime.
    local = len(m.local_layers)
    window = min(m.window or t, t)
    window_savings = 4 * d * local * (t - window)
    full_edges = t * (t + 1) // 2
    local_edges = window * t - window * (window - 1) // 2
    edges = full_edges * (c.layers - local) + local_edges * local
    causal_savings = 4 * d * (c.layers * t**2 - edges) // t
    draft_savings = 4 * d * m.k * (t**2 - full_edges) // t
    train = 3 * forward + (m.k + 1) * head + adjustment
    return dict(
        flops_token=matrix,
        wy_matrix_token=wy,
        wy_train_matrix_token=wy_train,
        wy_unit_triangular_token=solve,
        wy_train_unit_triangular_token=2 * solve,
        matrix_conv_and_solve_token=matrix + conv + solve,
        train_matrix_and_solve_token=train + 2 * solve,
        window_matrix_plus_conv_token=matrix + conv - window_savings,
        window_train_matrix_token=train - 3 * window_savings,
        legal_gqa_edges_one_document=edges,
        causal_gqa_matrix_plus_conv_token=matrix + conv - causal_savings,
        causal_gqa_train_matrix_token=train - 3 * (causal_savings + draft_savings),
        draft_training_matrix_saved_token=(1 - m.k) * (6 * draft + head),
        training_saved_vs_E0_pct=100 * (471_677_318 - train) / 471_677_318,
        all_expert_matrix_token=matrix + 2 * inactive,
        all_expert_matrix_plus_conv_token=matrix + 2 * inactive + conv,
        all_expert_train_matrix_token=train + 6 * inactive,
        canon_mac2_token=conv,
        matrix_plus_conv_token=matrix + conv,
        hc_mix_read_write_mac2_token=stream,
        skip_mac2_token=skip,
        matrix_conv_and_stream_mac2_token=matrix + conv + stream + skip,
        mtp_flops_token=draft_fwd,
        train_forward_flops_token=forward,
        main_train_matrix_token=3 * matrix + head + adjustment,
        mtp_train_matrix_token=3 * draft_fwd + m.k * head,
        train_total_matrix_token=train,
        ce_recompute_matrix_token=(m.k + 1) * head,
    )


def cost_row(m):
    row = {**storage(m), **analytical(m)}
    for key, base in (
        ("params", REFERENCE_PARAMS),
        ("flops_token", REFERENCE_FLOPS),
        ("matrix_plus_conv_token", REFERENCE_WITH_CANON),
    ):
        row[key + "_vs_E0_pct"] = round(100 * (row[key] / base - 1.0), 7)
    actual = (
        row["params"],
        row["active_params"],
        row["matrix_plus_conv_token"],
        row["train_total_matrix_token"],
    )
    if (
        actual != EXPECTED[m.name]
        or row["kv_all_bf16_bytes"] != (6_815_744 if m.local_layers else 12_845_056 + 1_048_576 * m.k)
        or row["mtp_params"] != m.k * 3_672_704
        or row["kv_bf16_bytes"] != (5_505_024 if m.local_layers else 12 * 1024**2)
        or row["copy_kv_bf16_bytes"] != 262_144
        or row["mtp_kv_bf16_bytes"] != m.k * 1_048_576
        or row["fast_bf16_bytes"] != (16_384 if m.fast else 0)
        or row["fast_params"] != (12 if m.fast else 0)
        or row["folded_ffn_gains"] != row["fast_params"]
        or row["polar_matrices"] != (384 if m.balanced else 252)
        or row["balanced_params"] != (16_777_728 if m.balanced else 0)
        or row["window_matrix_plus_conv_token"] != actual[2] - (14_155_776 if m.local_layers else 0)
        or row["canon_mac2_token"] != 98_304
        or row["canon_fp32_bytes"] != 147_456
        or row["router_params"] != len(m.sites) * m.c.d * EXPERTS
        or tuple(b.c.ff for b in m.layers) != widths(m.name)
    ):
        raise AssertionError(("unpaired default architecture", row))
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
    previous = [(m.layers[i].experts.path, m.layers[i].experts.capacity) for i in m.sites]

    def measure(path):
        m.configure_dispatch(path)
        m.zero_grad(set_to_none=True)
        with sdpa_kernel(SDPBackend.MATH):
            with torch.no_grad(), FlopCounterMode(display=False) as counter:
                m.eval()(x)
                inference = counter.get_total_flops()
            with FlopCounterMode(display=False) as counter:
                loss, _ = m.train()(x, y)
                forward = counter.get_total_flops()
                loss.backward()
                total = counter.get_total_flops()
        if not all(v % t == 0 for v in (inference, forward, total)):
            raise AssertionError((m.name, path, "nonintegral census", inference, forward, total))
        return inference // t, forward // t, total // t

    try:
        active = measure("exact")
        physical = measure("all") if m.sites else active
        expected = (
            row["flops_token"],
            row["train_forward_flops_token"],
            row["train_total_matrix_token"],
        )
        expected_all = (
            row["all_expert_matrix_token"],
            row["all_expert_matrix_token"] + row["mtp_flops_token"],
            row["all_expert_train_matrix_token"],
        )
        if active != expected or physical != expected_all:
            raise AssertionError((m.name, active, expected, physical, expected_all))
        row.update(
            counter_context=t,
            counted_inference=active[0],
            counted_train_forward=active[1],
            counted_train_total=active[2],
            counted_backward=active[2] - active[1],
            counted_all_inference=physical[0],
            counted_all_train_forward=physical[1],
            counted_all_train_total=physical[2],
            counter="FlopCounterMode",
        )
        return row
    finally:
        m.zero_grad(set_to_none=True)
        for i, (path, cap) in zip(m.sites, previous):
            m.layers[i].experts.path, m.layers[i].experts.capacity = path, cap
        m.train(was_training)


def write_csv(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
