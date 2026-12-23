"""Audit matrix products independently from pointwise work and from the optimizer."""
from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.utils.flop_counter import FlopCounterMode

from v7_core import BOS, V
from v7_optim import muon_flops


REFERENCE_PARAMS = 60_310_672
REFERENCE_FLOPS = 119_924_866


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
        pointer = cache.copy_kv.untyped_storage().nbytes()
        mtp = sum(s.kv.untyped_storage().nbytes() for s in drafts)
        ring = cache.conv.untyped_storage().nbytes() if m.canon else 0
    finally:
        m.cache_dtype = original
    return dict(model=m.name, context=m.c.context, logical_layers=m.c.layers,
                params=count(m), main_params=count(m)-count(m.mtp), mtp_params=count(m.mtp),
                layer_params=count(m.layers)+count(m.depth), mtp_k=m.k,
                canon_params=sum(count(b.canon) for b in m.layers),
                gate_params=sum(count(b.output_gate) for b in m.layers),
                mhc_params=sum(count(b.hc) for b in m.layers),
                ffn_widths=" ".join(str(b.c.ff) for b in m.layers),
                bf16_weights_bytes=2*count(m), kv_bf16_bytes=main, copy_kv_bf16_bytes=pointer,
                mtp_kv_bf16_bytes=mtp, kv_all_bf16_bytes=main+pointer+mtp,
                canon_fp32_bytes=ring, mhc_temporal_bytes=0,
                mhc_last_pair_fp32_bytes=2*m.c.d*4 if m.mhc else 0,
                bayes_fp32_bytes=16, muon_flops_update=muon_flops(m))


def analytical(m):
    """Two FLOPs per MAC, dense square QK and AV as in the v6 math-SDPA convention."""
    c = m.c
    d, t = c.d, c.context
    block = 2*d*d + 2*d*c.kv*c.head + 2*t*d
    mac = sum(block + 3*d*b.c.ff for b in m.layers)
    mac += c.layers * (d*c.heads*int(m.gated) + 2*2*d*4*int(m.mhc))
    mac += d*V + len(c.static_layers)*(d + 2*c.mem + 2*c.mem*d)
    h, k, n, v = c.sem_heads, c.sem_key, c.sem_side, c.sem_value
    mac += len(c.readers)*(2*h*k*d + 2*h*k*n + h*n*16 + h*v*d + d + h*v)
    mac += sum(2*d*(1+i//c.depth_stride) for i in range(1, c.layers))
    mac += 3*d*64 + 2*t*64 + d+65
    draft = 2*d*d + block + 3*d*c.ff + d*V
    matrix = 2*mac
    # The explicit four-tap stencil is pointwise to PyTorch's matrix counter.
    # Report the grouped convolution equivalent separately, never counted twice.
    conv = int(m.canon) * 2*c.layers * 2*d*4
    draft_fwd = 2*draft*m.k
    forward = matrix + draft_fwd
    # Both inputs of every matrix product require gradients. The memory-saving
    # CE tiles recompute every tied vocabulary projection once in backward.
    head = 2*d*V
    return dict(flops_token=matrix, canon_mac2_token=conv, matrix_plus_conv_token=matrix+conv,
                mtp_flops_token=draft_fwd, train_forward_flops_token=forward,
                main_train_matrix_token=3*matrix+head,
                mtp_train_matrix_token=3*draft_fwd+m.k*head,
                train_total_matrix_token=3*forward+(m.k+1)*head,
                ce_recompute_matrix_token=(m.k+1)*head)


def cost_row(m):
    row = {**storage(m), **analytical(m)}
    for key, base, tol in (("params", REFERENCE_PARAMS, .03), ("flops_token", REFERENCE_FLOPS, .04)):
        delta = row[key] / base - 1.
        row[key+"_vs_A0_pct"] = round(100*delta, 7)
        if abs(delta) > tol:
            raise AssertionError((m.name, key, delta))
    if (row["params"] != REFERENCE_PARAMS or row["matrix_plus_conv_token"] != REFERENCE_FLOPS
            or row["mtp_params"] != 3_672_704 or row["kv_bf16_bytes"] != 12*1024**2):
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
    y = torch.arange(1, t+1)[None, :] % V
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
        for recorded, key in ((inference, "flops_token"), (forward, "train_forward_flops_token"),
                              (total, "train_total_matrix_token")):
            if recorded != t*row[key]:
                raise AssertionError((m.name, key, recorded, t*row[key]))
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
