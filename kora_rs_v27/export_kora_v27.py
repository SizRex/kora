"""Export CPU-only Kora v2.7 checkpoints as aligned, checksummed KORA2 images."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import zlib

for _key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[_key] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
sys.dont_write_bytecode = True

import torch

torch.set_num_threads(2)
MAGIC = b"KORA2\0\0\0"
PREFIX = struct.Struct("<8sIIQQ32s")
VERSION = 2
FORMATS = ("FP32", "BF16", "Q8_0", "Q4_0")
HASHES = (
    ((7639, 1000003, 2000000011), (29717, 1000033, 2000000033),
     (53411, 1000037, 2000000063), (79193, 1000039, 2000000087)),
    ((9157, 1000003, 2000000089), (41611, 1000033, 2000000099),
     (67801, 1000037, 2000000137), (95203, 1000081, 2000000141)),
)
SPECIAL = ("<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>",
           "<|end|>", "<think>", "</think>")
PRODUCTION = dict(vocab=32768, d=768, layers=14, heads=12, kv=4, context=4096,
                  theta=500_000, dense_layers=2, ff=3168, shared=1440,
                  experts=24, top_k=2, expert_width=864, bi=262144, tri=262144,
                  mem=64, static_layers=(1, 10), readers=(3, 7, 10), sem_heads=4,
                  sem_side=128, sem_key=32, sem_value=128, sem_lambda=0.5,
                  depth_stride=3, enable_mtp=False)


def align(n):
    return (n + 63) & ~63


def json_bytes(header):
    return json.dumps(header, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def topology(config=None):
    """The pilot's BOS is an input-only embedding. Production BOS is token zero."""
    pilot = config is None
    if pilot:
        config = dict(PRODUCTION, vocab=16384, d=512, layers=12, heads=8, context=1024,
                      theta=50000, ff=2304, experts=12, expert_width=576,
                      bi=65536, tri=65536, readers=(3, 6, 9), sem_side=64, sem_value=64)
    c = config
    n, d = c["layers"], c["d"]
    if pilot:
        widths = [2304, 2304] + [1152] * 6 + [1104, 1054, 2256, 2256]
        sites = list(range(2, 10))
    else:
        sites = list(range(c["dense_layers"], n))
        widths = [c["shared"] if i in sites else c["ff"] for i in range(n)]
    if not (c["top_k"] == 2 <= c["experts"] and d % c["heads"] == 0
            and d // c["heads"] % 4 == 0 and c["heads"] % c["kv"] == 0
            and c["sem_side"] >= 4 and not c["sem_side"] & (c["sem_side"] - 1)
            and c["sem_key"] >= 8 and c["mem"] % 4 == 0):
        raise ValueError("Unsupported GQA, expert or memory topology")
    depth = list(range(0, n, c["depth_stride"]))
    if len(depth) < 4:
        raise ValueError("G3 requires at least four depth checkpoints")
    for group in (c["static_layers"], c["readers"], sites):
        if not group or list(group) != sorted(set(group)) or min(group) < 0 or max(group) >= n:
            raise ValueError("Invalid injection sites")
    return dict(
        d_model=d, n_layers=n, n_heads=c["heads"], n_kv_heads=c["kv"],
        vocab_size=c["vocab"], embedding_rows=c["vocab"] + int(pilot),
        bos_id=c["vocab"] if pilot else 0, missing_history=c["vocab"] + int(pilot),
        context=c["context"], theta=c["theta"], rms_eps=1e-5,
        dense_widths=widths, moe_layers=sites, n_experts=c["experts"],
        expert_width=c["expert_width"], top_k=2, engram_sites=list(c["static_layers"]),
        engram_heads=8, engram_moduli=[c["bi"], c["tri"]], engram_slice=c["mem"] // 4,
        sem_sites=list(c["readers"]), sem_heads=c["sem_heads"], sem_side=c["sem_side"],
        sem_key=c["sem_key"], sem_value=c["sem_value"], sem_lambda=c["sem_lambda"],
        sem_tie=2**-15 if pilot else 0.0, depth_ckpts=depth, g3_backout=depth[1:4],
        post_dims=[d - 19 if pilot and i == 10 else d for i in range(n)],
        dual_copy_heads=2, has_mtp=c["enable_mtp"], mtp_width=c["ff"] if c["enable_mtp"] else 0,
    )


def shapes(t):
    """Single shape contract for strict conversion and deterministic benchmark data."""
    d, heads = t["d_model"], t["n_heads"]
    head, kv = d // heads, t["n_kv_heads"]
    a, n, k, v = (t[f"sem_{x}"] for x in ("heads", "side", "key", "value"))
    e, w = t["n_experts"], t["expert_width"]
    width = t["engram_slice"]
    s = {"emb.weight": (t["embedding_rows"], d), "final.weight": (d,),
         "backout_lam": (3,), "backout_beta": (), "bank.k1": (a, n, k),
         "bank.k2": (a, n, k), "bank.u": (a, n, 16), "bank.values.weight": (a*n*n, v)}

    def block(p, ff, post):
        for name, dims in {"pre": (d,), "post": (post,), "qn": (head,), "kn": (head,),
                           "q": (d, d), "kv": (2*kv*head, d), "out": (d, d),
                           "up": (ff, d), "down": (d, ff)}.items():
            s[f"{p}.{name}.weight"] = dims

    for i, ff in enumerate(t["dense_widths"]):
        p = f"layers.{i}"
        block(p, ff, t["post_dims"][i])
        s[f"{p}.output_gate.weight"] = (heads, d)
        for j in (0, 1):
            s[f"{p}.canon.{j}.weight"] = (4, d)
            s[f"{p}.hc.{j}.proj.weight"] = (4, 2*d)
        if i:
            s[f"depth.{i}.query"] = (d,)
            s[f"depth.{i}.value_logits"] = (kv,)
            s[f"depth.{i}.identity_logit"] = ()
        if i in t["moe_layers"]:
            s[f"{p}.experts.up"] = (e, w, d)
            s[f"{p}.experts.down"] = (e, d, w)
            s[f"{p}.experts.bias"] = (e,)
            s[f"{p}.experts.router.weight"] = (e, d)
    for i, modulus in enumerate(t["engram_moduli"]):
        s[f"memory.tables.{i}.weight"] = (4*modulus, width)
    for j in range(len(t["engram_sites"])):
        s[f"memory.gates.{j}.weight"] = (1, d + 8*width)
        s[f"memory.gates.{j}.bias"] = (1,)
        s[f"memory.out.{j}.weight"] = (d, 8*width)
    for i in t["sem_sites"]:
        for name, dims in {"pre.weight": (d,), "query.weight": (2*a*k, d),
                           "log_tau": (a,), "b1": (a, n), "b2": (a, n),
                           "read.weight": (a*v,), "out.weight": (d, a*v),
                           "gate.weight": (1, d+a*v), "gate.bias": (1,)}.items():
            s[f"semantic.{i}.{name}"] = dims
    pointer = {"q.weight": (64, d), "k.weight": (64, d), "v.weight": (64, d),
               "qn_w": (2, 32), "kn_w": (2, 32), "log_scale": (2,), "beta1": (2,),
               "beta2": (2,), "w_sharp": (2,), "u_cmp": (3,), "self_bias_1": (),
               "head_ctrl.weight": (4, d), "head_ctrl.bias": (4,), "gate.weight": (1, d+65),
               "gate.bias": (1,), "confidence": ()}
    for i in (0, 1):
        pointer[f"witness.{i}.trust"] = pointer[f"witness.{i}.credit"] = ()
    s.update({"pointer." + key: val for key, val in pointer.items()})
    if t["mtp_width"]:
        block("mtp.block", t["mtp_width"], d)
        for part in ("hn", "en", "final"):
            s[f"mtp.{part}.weight"] = (d,)
        s["mtp.fuse.weight"] = (d, 2*d)
    if t.get("has_flash"):
        block("flash.block", 2*d, d)
        s.update({"flash.fuse.weight": (d, 5*d), "flash.slot": (9, d), "flash.mask": (d,),
                  "flash.final.weight": (d,), "flash.hint_gate.weight": (1, 10),
                  "flash.hint_gate.bias": (1,), "flash.survival.weight": (1, d+16),
                  "flash.survival.bias": (1,)})
    return s


def metadata(t, *, source, seed=None, tokenizer_sha256=None):
    if tokenizer_sha256 is not None and not re.fullmatch("[a-f0-9]{64}", tokenizer_sha256):
        raise ValueError("Invalid tokenizer digest")
    pilot = t["bos_id"] != 0
    d, n, e = t["d_model"], t["n_layers"], t["n_experts"]
    total = sum(math.prod(shape) for name, shape in shapes(t).items()
                if not name.endswith((".experts.bias", ".b1", ".b2")))
    inactive = len(t["moe_layers"])*(e-2)*2*d*t["expert_width"]
    return dict(
        format="KORA2", version=VERSION, topology=t, source=source, synthetic_seed=seed,
        architecture="kora-v2.7-relu2" if pilot else "kora-v2.7plus-relu2",
        counts=dict(stored=total, active=total-inactive, inactive=inactive),
        tokenizer_sha256=tokenizer_sha256,
        special_ids={"<|bos|>": t["bos_id"]} if pilot else dict(zip(SPECIAL, range(8))),
        tied_output="emb.weight", block_order=["depth_route", "static", "semantic", "attention", "feed_forward"],
        rope=dict(pairing="split_half", pairs=d//t["n_heads"]//4, grid_width=d//t["n_heads"],
                  theta=t["theta"], positions="document_relative"),
        mhc2=dict(seed_roll=d//2, seed_gain=0.05, read=[0.6, 0.4],
                  priors=[3.0, 0.0, 0.2, -0.2], write_gain=2.0),
        canon_lags=[0, 1, 2, 3], tap_stage="pre_route_rms0",
        experts=dict(shape="expert,out,in", tie="first_max", routing="logits_plus_bias",
                     weights="raw_softmax", gain=2),
        engram=dict(hashes=HASHES, types=["bi"]*3+["skip2"]+["tri"]*3+["skip2"]),
        semantic=dict(shortlist=8, top=4, xor_width=16, tau_bounds=[2, 32], selector="additive_then_xor"),
        pointer=dict(heads=2, width=32, guard="log_pmax_clamp_-12_0", key_lag=1, witness=True),
        mtp=dict(proposals=int(t["has_mtp"]), family="causal_joint", previous_hidden_lag=1),
        layout=dict(order="little_endian", alignment=64, offsets="relative_to_payload",
                    linear="out,in", embedding="token,channel", kv="K_then_V",
                    Q8_0="signed_i8_rows_then_aligned_fp32_row_scales",
                    Q4_0="32_values_low16_high16_offset8_then_aligned_fp16_block_scales"),
        layers=[dict(index=i, attention="global", ffn="relu2", routed=i in t["moe_layers"],
                     width=t["dense_widths"][i]) for i in range(n)],
    )


def checked_weights(state, t):
    expected = shapes(t)
    state = {k: v for k, v in state.items() if not k.endswith((".ema", ".ema1", ".ema2"))}
    if set(state) != set(expected):
        raise ValueError(f"Missing tensors {sorted(expected.keys() - state.keys())}, "
                         f"unexpected tensors {sorted(state.keys() - expected.keys())}")
    for key, shape in expected.items():
        w = state[key]
        if (not isinstance(w, torch.Tensor) or w.device.type != "cpu" or not w.is_floating_point()
                or tuple(w.shape) != shape):
            raise ValueError(f"{key} must be a floating CPU tensor of shape {shape}")
    return state


def weights_digest(weights):
    """Match posttrain_common.weights_digest without importing training code."""
    h = hashlib.sha256()
    for name in sorted(weights):
        t = weights[name].detach().cpu().contiguous()
        h.update(json.dumps([name, list(t.shape), str(t.dtype)]).encode())
        h.update(raw(t))
    return h.hexdigest()


def attach_flash(meta, target, head, spec, *, snapshot=False):
    """A Stage 2 masked-block sidecar can coexist with the causal joint MTP."""
    t = meta["topology"]
    if (head is None) != (spec is None):
        raise ValueError("Missing or orphaned KoraFlash sidecar")
    if head is None:
        return meta, target
    d = t["d_model"]
    if len(t["depth_ckpts"]) != 5 or t["bos_id"] != 0:
        raise ValueError("KoraFlash requires five production depth anchors")
    expected = dict(family="koraflash_masked_block_v1", proposals=1, capacity=1, layers=1,
                    tap_ids=t["depth_ckpts"], tap_stage="pre_route_rms0", tap_dtype="float32",
                    rms_eps=t["rms_eps"], heads=t["n_heads"], kv=t["n_kv_heads"],
                    head_dim=d//t["n_heads"], ffn=2*d, history=256, hints=False,
                    calibration="unfitted", tied_output="emb.weight",
                    parameters=sum(v.numel() for v in head.values()))
    if any(json_bytes(spec.get(k)) != json_bytes(v) for k, v in expected.items()):
        raise ValueError("Unsupported KoraFlash metadata")
    target = checked_weights(target, t)
    binding = dict(sha256=weights_digest(head), target_sha256=weights_digest(target),
                   tokenizer_sha256=meta["tokenizer_sha256"])
    if not snapshot and any(k not in spec or spec[k] != v for k, v in binding.items()):
        raise ValueError("KoraFlash sidecar binding mismatch")
    t.update(has_mtp=True, has_flash=True)
    meta.update(source="posttrain_resume" if snapshot else "posttrain",
                koraflash=dict(expected, **binding), joint_mtp=meta["mtp"],
                mtp=dict(family=expected["family"], proposals=1, history=256, tied_output="emb.weight"))
    meta["counts"]["sidecar"] = expected["parameters"]
    merged = dict(target)
    merged.update({"flash."+name: tensor for name, tensor in head.items()})
    return meta, checked_weights(merged, t)


def load_checkpoint(path):
    path = Path(path)
    if path.is_dir():
        path = path / "export.pt"
    post = re.fullmatch(r"update-(\d+)-cycle-(\d+)-([a-f0-9]{64})\.pt", path.name)
    if post and file_sha(path) != post[3]:
        raise ValueError("Post-training checkpoint SHA-256 mismatch")
    tag = re.fullmatch(r"step-(\d+)-tok-(\d+)-[\w]+-([a-f0-9]{64})\.pt", path.name)
    if tag and file_sha(path) != tag[3]:
        raise ValueError("Resume checkpoint SHA-256 mismatch")
    try:
        p = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    except RuntimeError as err:
        if "mmap" not in str(err):
            raise
        p = torch.load(path, weights_only=True, map_location="cpu")
    if "state_dict" in p:
        if set(p.get("flags", ())) - {"j3", "d1", "d2", "d3", "d4", "d5", "e1", "e2", "e3", "e4", "e5"}:
            raise ValueError("This pilot changes inference behavior")
        t = topology()
        meta = metadata(t, source="pilot")
        state = p["state_dict"]
    elif "meta" in p and "weights" in p:
        m = p["meta"]
        if (m.get("format"), m.get("version"), m.get("architecture")) != (
                "KORA2", 2, "kora-v2.7plus-relu2"):
            raise ValueError("Unknown production export")
        t = topology(m["config"])
        meta = metadata(t, source="production", tokenizer_sha256=m.get("tokenizer_sha256"))
        for key in ("tied_output", "special_ids", "rope", "mhc2", "layers", "block_order", "pointer"):
            if key in m and json_bytes(m[key]) != json_bytes(meta[key]):
                raise ValueError(f"Incompatible production {key}")
        if "engram" in m and json_bytes(m["engram"]["hashes"]) != json_bytes(HASHES):
            raise ValueError("Incompatible production hash constants")
        for key, expected in meta["counts"].items():
            if "counts" in m and m["counts"][key] != expected:
                raise ValueError(f"Incompatible {key} parameter count")
        state = p["weights"]
        if path.with_suffix(".json").is_file() and path.name == "export.pt":
            manifest = json.loads(path.with_suffix(".json").read_bytes())
            if manifest.pop("sha256", None) != file_sha(path) or json_bytes(manifest) != json_bytes(m):
                raise ValueError("Export manifest checksum or metadata mismatch")
        if m.get("has_mtp", t["has_mtp"]) != (t["has_mtp"] or p.get("koraflash") is not None):
            raise ValueError("Missing or inconsistent KoraFlash payload")
        return attach_flash(meta, checked_weights(state, t), p.get("koraflash"), m.get("koraflash"))
    elif p.get("format") == "kora-posttrain-v1":
        if post and (int(post[1]), int(post[2])) != (p["step"], p["cycle"]):
            raise ValueError("Post-training checkpoint position mismatch")
        contract = p["contract"]
        t = topology(contract["config"])
        meta = metadata(t, source="posttrain_resume", tokenizer_sha256=contract.get("tokenizer_sha256"))
        state = checked_weights(p["model"], t)
        return attach_flash(meta, state, p.get("koraflash"), contract.get("flash"), snapshot=True)
    elif p.get("format") == "kora-510m-resume-v1":
        if tag and (int(tag[1]), int(tag[2])) != (p["step"], p["tokens"]):
            raise ValueError("Resume checkpoint position mismatch")
        t = topology(p["contract"]["model"])
        meta = metadata(t, source="resume", tokenizer_sha256=p["contract"].get("tokenizer_sha256"))
        state = p["model"]
    else:
        raise ValueError("Expected a Wave 11 snapshot, production export or production resume checkpoint")
    return meta, checked_weights(state, t)


def synthetic(seed=4829, *, mtp=False):
    """Initialize the full production shapes on CPU, without external project imports."""
    t = topology(dict(PRODUCTION, enable_mtp=mtp))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    state = {}
    priors = {"backout_beta": 0.6, "pointer.beta1": [1.5, 0.25], "pointer.beta2": [2.0, 0.25],
              "pointer.witness.0.credit": 0.6, "pointer.witness.0.trust": 0.35,
              "pointer.witness.1.credit": 0.2, "pointer.witness.1.trust": 0.15,
              "pointer.confidence": -0.35, "pointer.gate.bias": -2.0}
    for name, shape in sorted(shapes(t).items()):
        z = torch.empty(shape, dtype=torch.float32, device="cpu")
        if name in priors:
            z.copy_(torch.tensor(priors[name]))
        elif name.endswith(("pre.weight", "post.weight", "qn.weight", "kn.weight", "qn_w",
                            "kn_w", "final.weight", "read.weight", "hn.weight", "en.weight")):
            z.fill_(1)
        elif ".canon." in name:
            z.zero_()[0].fill_(1)
        elif name.endswith(".identity_logit"):
            z.fill_(2.2)
        elif name.endswith(".value_logits"):
            z.fill_(-1.5)
        elif name.endswith(".log_tau"):
            z.fill_(math.log(8.0))
        elif name.endswith(".gate.bias"):
            z.fill_(-0.3)
        elif name.startswith("memory.gates.") and name.endswith(".bias"):
            z.fill_(-2.0)
        elif name.endswith(".query"):
            z.normal_(std=0.1/math.sqrt(t["d_model"]), generator=gen)
        elif name in ("emb.weight", "bank.values.weight") or name.startswith("memory.tables."):
            z.normal_(std=0.02, generator=gen)
        elif name.startswith("bank."):
            z.normal_(std=1/math.sqrt(shape[-1]), generator=gen)
        elif name.endswith((".b1", ".b2")) or len(shape) < 2 or name.startswith("pointer.head_ctrl."):
            z.zero_()
        elif name.endswith((".out.weight", ".down.weight", ".experts.down")):
            z.normal_(std=0.02/math.sqrt(2*t["n_layers"]), generator=gen)
        elif name.endswith(".router.weight"):
            z.normal_(std=0.001, generator=gen)
        elif ".hc." in name:
            z.normal_(std=0.003, generator=gen)
        elif name.endswith(".gate.weight"):
            z.normal_(std=0.01, generator=gen)
        else:
            bound = 1/math.sqrt(shape[-1])
            z.uniform_(-bound, bound, generator=gen)
        state[name] = z
    return metadata(t, source="synthetic", seed=seed), state


def storage(name, mode, engram=None):
    if mode == "FP32":
        return mode
    if name.startswith("memory.tables."):
        return engram or ("BF16" if mode == "BF16" else "Q8_0")
    if (name in ("emb.weight", "bank.values.weight", "mtp.fuse.weight", "flash.fuse.weight")
            or name.startswith("memory.out.")
            or name.endswith((".experts.up", ".experts.down"))
            or re.fullmatch(r"(layers\.\d+|mtp\.block|flash\.block)\.(q|kv|out|up|down)\.weight", name)
            or re.fullmatch(r"semantic\.\d+\.(query|out)\.weight", name)):
        return mode
    # The per-head output gate, semantic keys, router, pointer and other controls stay FP32.
    return "FP32"


def byte_count(shape, dtype):
    size = math.prod(shape)
    if dtype in ("FP32", "BF16"):
        return size * (4 if dtype == "FP32" else 2)
    cols = shape[-1]
    rows = size // cols
    if dtype == "Q8_0":
        return align(size) + 4*rows
    if dtype == "Q4_0":
        blocks = rows * ((cols + 31)//32)
        return align(blocks*16) + 2*blocks
    raise ValueError(f"Unknown dtype {dtype}")


def raw(t):
    return memoryview(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy())


def encoded(tensor, dtype):
    """Bound conversion scratch even on the production embedding and expert banks."""
    cols = tensor.shape[-1] if tensor.ndim else 1
    matrix = tensor.detach().reshape(-1, cols)
    scales = []
    packed = 0
    for part in matrix.split(max(1, (1 << 20) // cols)):
        x = part.float()
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite input tensor")
        if dtype == "FP32":
            yield raw(x)
        elif dtype == "BF16":
            rounded = x.bfloat16()
            if not torch.isfinite(rounded).all():
                raise ValueError("BF16 overflow")
            yield raw(rounded)
        elif dtype == "Q8_0":
            scale = x.abs().amax(dim=1) / 127
            scale.masked_fill_(scale == 0, 1)
            scales.append(scale)
            packed += x.numel()
            yield raw((x / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8))
        elif dtype == "Q4_0":
            if cols % 32:
                x = torch.nn.functional.pad(x, (0, -cols % 32))
            blocks = x.reshape(-1, 32)
            lo, hi = torch.aminmax(blocks, dim=1)
            # Map the signed extremum to -8. Use the actual stored scale for rounding.
            scale = (torch.where(-lo >= hi, lo, hi) * -0.125).half()
            if not torch.isfinite(scale).all():
                raise ValueError("Q4_0 scale overflow")
            scales.append(scale)
            denom = scale.float()
            denom.masked_fill_(denom == 0, 1)
            q = (blocks / denom[:, None]).round_().clamp_(-8, 7).add_(8).to(torch.uint8)
            packed += len(q)*16
            yield raw(q[:, :16] | (q[:, 16:] << 4))
        else:
            raise ValueError(f"Unknown dtype {dtype}")
    if scales:
        yield bytes(align(packed) - packed)
        yield raw(torch.cat(scales))


@torch.inference_mode()
def export(meta, weights, output, mode="BF16", engram=None):
    mode = mode.upper()
    if sys.byteorder != "little" or mode not in FORMATS or engram not in (None, "BF16", "Q8_0"):
        raise ValueError("KORA2 requires little-endian storage and a supported mode")
    weights = checked_weights(weights, meta["topology"])
    table, offset = {}, 0
    for name in sorted(weights):
        shape = list(weights[name].shape)
        dtype = storage(name, mode, engram)
        size = byte_count(shape, dtype)
        table[name] = dict(shape=shape, dtype=dtype, offset=offset, nbytes=size, crc32="00000000")
        offset += align(size)
    header = dict(meta, mode=mode, tensors=table)
    hlen = len(json_bytes(header))
    base = align(PREFIX.size + hlen)
    total = base + offset
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".partial", delete=False) as f:
            tmp = Path(f.name)
            f.write(bytes(base))
            for name, info in table.items():
                if f.tell() != base + info["offset"]:
                    raise ValueError(f"Misaligned tensor {name}")
                crc = 0
                for piece in encoded(weights[name], info["dtype"]):
                    f.write(piece)
                    crc = zlib.crc32(piece, crc)
                info["crc32"] = f"{crc:08x}"
                if f.tell() - base - info["offset"] != info["nbytes"]:
                    raise ValueError(f"Incorrect storage length for {name}")
                f.write(bytes(align(f.tell()) - f.tell()))
            data = json_bytes(header)
            if f.tell() != total or len(data) != hlen:
                raise ValueError("Inconsistent header or payload length")
            f.seek(PREFIX.size)
            f.write(data)
            f.flush()
            f.seek(PREFIX.size)
            digest = hashlib.file_digest(f, "sha256").digest()
            prefix = PREFIX.pack(MAGIC, VERSION, hlen, base, total, digest)
            f.seek(0)
            f.write(prefix)
            f.flush()
            os.fsync(f.fileno())
        with tmp.open("rb") as f:
            if (tmp.stat().st_size != total or f.read(PREFIX.size) != prefix
                    or hashlib.file_digest(f, "sha256").digest() != digest):
                raise OSError("KORA2 readback checksum mismatch")
        os.replace(tmp, out)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return dict(file=out.name, bytes=total, payload_sha256=digest.hex(), mode=mode,
                tensors=len(table), counts=meta["counts"], source=meta["source"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", "--checkpoint", type=Path)
    source.add_argument("--synthetic-510m", action="store_true")
    parser.add_argument("--seed", type=int, default=4829)
    parser.add_argument("--all-modes", action="store_true",
                        help="Generate BF16, Q8_0 and Q4_0 synthetic images under --out DIRECTORY")
    parser.add_argument("--mtp", action="store_true", help="Include the synthetic one-token draft")
    parser.add_argument("--tokenizer", type=Path, help="Record or verify the tokenizer SHA-256")
    parser.add_argument("--out", type=Path, required=True)
    storage_group = parser.add_mutually_exclusive_group()
    storage_group.add_argument("--mode", "--dtype", type=str.upper, choices=FORMATS, default="BF16")
    for flag, name in (("--fp32", "FP32"), ("--bf16", "BF16"), ("--q8", "Q8_0"), ("--q4", "Q4_0")):
        storage_group.add_argument(flag, dest="mode", action="store_const", const=name)
    parser.add_argument("--engram", type=str.upper, choices=("BF16", "Q8_0"))
    args = parser.parse_args()
    if args.all_modes and (not args.synthetic_510m or args.out.is_file()):
        parser.error("--all-modes expects --synthetic-510m and --out DIRECTORY")
    if args.mtp and not args.synthetic_510m:
        parser.error("--mtp only applies to synthetic data. Checkpoint topology is automatic.")
    source_path = (args.weights / "export.pt" if args.weights and args.weights.is_dir() else args.weights)
    if any(p and args.out.resolve() == p.resolve() for p in (source_path, args.tokenizer)):
        parser.error("Output would overwrite an input")
    if args.synthetic_510m:
        meta, weights = synthetic(args.seed, mtp=args.mtp)
    else:
        meta, weights = load_checkpoint(args.weights)
    if args.tokenizer:
        digest = file_sha(args.tokenizer)
        if meta["tokenizer_sha256"] not in (None, digest):
            parser.error("Tokenizer SHA-256 mismatch")
        meta["tokenizer_sha256"] = digest
        if "koraflash" in meta:
            meta["koraflash"]["tokenizer_sha256"] = digest
    if args.all_modes:
        for mode in ("BF16", "Q8_0", "Q4_0"):
            name = f"synthetic-{mode.lower()}.kora2"
            print(json.dumps(export(meta, weights, args.out / name, mode, args.engram)), flush=True)
    else:
        print(json.dumps(export(meta, weights, args.out, args.mode, args.engram)))


if __name__ == "__main__":
    main()
