"""Measured forward matrix costs at C=1024, plus a separate analytical cross-check."""
import csv
import math
from pathlib import Path

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.utils.flop_counter import FlopCounterMode

from v6_core import BOS, V
from v6_delta import HEADS, DIM, CHUNK
from v6_optim import muon_flops


def count(module):
    return sum(p.numel() for p in module.parameters()) if module is not None else 0


def storage(m):
    """Allocate real cache layouts, including the two auxiliary token-indexed buffers."""
    original = m.cache_dtype
    try:
        m.cache_dtype = torch.bfloat16
        cache = m.make_cache()
        draft = m.make_cache(draft=True)
        main, pointer, mtp = (a.untyped_storage().nbytes() for a in (cache.kv, cache.copy_kv, draft.kv))
    finally:
        m.cache_dtype = original
    blocks = count(m.layers) + count(m.reverse)
    layers = blocks + count(m.delta) + count(m.depth)
    return dict(model=m.name, sem_mode=m.sem_mode, logical_layers=m.c.layers,
                physical_layers=len(m.layers), params=count(m), layer_params=layers,
                block_and_reverse_params=blocks, delta_params=count(m.delta), depth_params=count(m.depth),
                mtp_params=count(m.mtp), bf16_weights_bytes=2*count(m), bf16_layer_bytes=2*layers,
                kv_bf16_bytes=main, copy_kv_bf16_bytes=pointer, mtp_kv_bf16_bytes=mtp,
                kv_all_bf16_bytes=main+pointer+mtp, state_fp32_bytes=HEADS*DIM**2*4 if m.delta else 0,
                bayes_fp32_bytes=16, context=m.c.context, muon_flops_update=muon_flops(m))


def analytical(m):
    """Matrix FLOPs only. Full products for QK and AV, as in the math SDPA backend."""
    c = m.c
    d, t = c.d, c.context
    block = 2*d*d + 2*d*c.kv*c.head + 2*t*d
    mac = sum(block + 3*d*m.layers[index].c.ff for index in m.sequence)
    if m.folded:
        mac += 6 * (2*d*16 - 2*d*c.kv*c.head)
    mac += d*V + len(c.static_layers)*(d + 2*c.mem + 2*c.mem*d)
    h, k, n, v = c.sem_heads, c.sem_key, c.sem_side, c.sem_value
    bonus = h*n*16 if m.bank.u is not None else 0
    mac += len(c.readers)*(2*h*k*d + 2*h*k*n + bonus + h*v*d + d + h*v)
    mac += sum(2*d*(1+i//c.depth_stride) for i in range(1, c.layers))
    mac += 3*d*64 + 2*t*64 + d+65
    solve = 0
    if m.delta is not None:
        if t % CHUNK:
            raise ValueError("the reference cost assumes whole WY chunks")
        mac += d*HEADS*(4*DIM+4)
        mac += HEADS*(4*CHUNK*DIM + 3*DIM**2 + DIM**3//CHUNK)
        solve = HEADS*(CHUNK-1)*2*DIM
    draft = 2*d*d + block + 3*d*c.ff + d*V
    return 2*mac, solve, 2*draft


def solve_flops(a, b, *, upper, unitriangular=False, left=True, **kwargs):
    if upper or not unitriangular or not left or a[:-1] != b[:-1]:
        raise ValueError("unexpected triangular system")
    # n(n-1)/2 entries below the diagonal, one multiply and one subtract per RHS.
    return math.prod(b[:-2]) * a[-1] * (a[-1]-1) * b[-1]


@torch.no_grad()
def measure_cost(m):
    if m.emb.weight.device.type != "cpu":
        raise ValueError("run the reproducible counter on CPU")
    m.eval()
    t = m.c.context
    x = torch.arange(t)[None, :] % V
    x[0, 0] = BOS
    y = torch.arange(1, t+1)[None, :] % V
    op = torch.ops.aten.linalg_solve_triangular
    def measure(labels):
        with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False, custom_mapping={op: solve_flops}) as counter:
            m(x, labels)
        ops = counter.get_flop_counts()["Global"]
        if any(value % t for value in ops.values()):
            raise ArithmeticError("nonintegral matrix work per token")
        return counter.get_total_flops()//t, ops.get(op, 0)//t
    forward, wy = measure(None)
    training, train_wy = measure(y)
    raw, expected_wy, draft = analytical(m)
    if (forward, wy, training, train_wy) != (raw+expected_wy, expected_wy, raw+expected_wy+draft, expected_wy):
        raise AssertionError((m.name, forward, wy, training, raw, expected_wy, draft))
    return dict(**storage(m), flops_token=forward, raw_mm_flops_token=raw, wy_solve_flops_token=wy,
                train_forward_flops_token=training, mtp_flops_token=draft)


def compare_costs(rows):
    ref = next((row for row in rows if row["model"].startswith("V4_")), None)
    if not ref:
        return rows
    for row in rows:
        for column, key in (("layer", "layer_params"), ("total", "params"), ("kv", "kv_bf16_bytes"),
                            ("kv_all", "kv_all_bf16_bytes")):
            row[column+"_saving_vs_V4_pct"] = round(100*(1 - row[key]/ref[key]), 6)
    return rows


def write_csv(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

