"""CPU-only PyTorch reference exporter for Burn parity checks on Kora mini_510m.

Imports `kora_510m_prod/config_510m.py` and `model_510m.py` read-only, runs a
deterministic FP32 CPU forward pass in both `eval` and `train` modes (with
`dropout=0.0, pointer_dropout=0.0, sigreg="off"`), and exports all model
parameters/buffers, inputs, and reference intermediates into a zero-dependency
little-endian binary file (`KBIN0001`) plus a human-readable JSON summary.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import struct
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

# Force strict 0% GPU execution before importing torch.
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch

ROOT_DIR = Path(__file__).resolve().parent
PROD_DIR = ROOT_DIR.parent / "kora_510m_prod"
if str(PROD_DIR) not in sys.path:
    sys.path.insert(0, str(PROD_DIR))

from config_510m import BOS, IGNORE, mini_510m  # noqa: E402
from model_510m import Kora510M, document_layout  # noqa: E402

MAGIC = b"KBIN0001"
DTYPE_F32 = 0
DTYPE_I32 = 1
SEED = 4829


def build_parity_batch() -> Tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic [2, 32] int64 (x, y) tokens with vocab=128, BOS=0.

    Properties exercised simultaneously:
    - Multiple BOS boundaries inside both rows, with asymmetric positions:
      row 0 has BOS at [0, 16]; row 1 has BOS at [0, 12, 22].
    - Repeated 2-grams, 3-grams, and 4-grams within every document so
      SkipHashEngram, SharedSemBank, DualCopyDoc, and Witness are all active.
    - Shared prefixes placed immediately after BOS boundaries (e.g., [11, 22]
      across doc 0a -> 0b, [19, 27] across doc 1a -> 1b, [61, 73] across
      doc 1b -> 1c) to catch any cross-document leakage.
    - Standard next-token targets y = seq[:, 1:], where y == BOS marks ignored
      end-of-document transitions (masked to IGNORE=-100 inside Kora510M.forward).
    """
    seq0 = [
        # Doc 0a (pos 0..15): repeated 2/3/4-grams (11,22,33,44) and (22,33)
        0, 11, 22, 33, 44, 11, 22, 33, 44, 55, 11, 22, 33, 44, 22, 33,
        # Doc 0b (pos 16..31): cross-BOS trap (11,22) then repeated (71,82,93,104)
        0, 11, 22, 71, 82, 93, 71, 82, 93, 104, 71, 82, 93, 104, 82, 93,
        # Target at pos 31 -> 104 (continues (82,93)->104 in Doc 0b)
        104,
    ]
    seq1 = [
        # Doc 1a (pos 0..11): repeated (19,27,35) and (19,27,35,43)
        0, 19, 27, 35, 19, 27, 35, 43, 19, 27, 35, 43,
        # Doc 1b (pos 12..21): cross-BOS trap (19,27) then repeated (61,73,85)
        0, 19, 27, 61, 73, 85, 61, 73, 85, 97,
        # Doc 1c (pos 22..31): cross-BOS trap (61,73) then repeated (101,112,123)
        0, 61, 73, 101, 112, 123, 101, 112, 123, 101,
        # Target at pos 31 -> 112 (continues (123,101)->112 in Doc 1c)
        112,
    ]
    assert len(seq0) == 33 and len(seq1) == 33
    seq = torch.tensor([seq0, seq1], dtype=torch.int64, device="cpu")
    assert int(seq.min().item()) == BOS and int(seq.max().item()) < 128
    x = seq[:, :-1].contiguous()
    y = seq[:, 1:].contiguous()
    return x, y


def _tensor_to_le_bytes(tensor: torch.Tensor, dtype_code: int) -> Tuple[List[int], bytes]:
    """Convert a tensor into exact shape dims and contiguous little-endian bytes."""
    if dtype_code == DTYPE_F32:
        t = tensor.detach().cpu().to(torch.float32).contiguous().clone()
        fmt_char = "f"
    elif dtype_code == DTYPE_I32:
        t = tensor.detach().cpu().to(torch.int32).contiguous().clone()
        fmt_char = "i"
    else:
        raise ValueError(f"Unsupported dtype_code: {dtype_code}")

    dims = [int(d) for d in t.shape]
    numel = math.prod(dims) if dims else 1
    assert t.numel() == numel, f"numel mismatch: {t.numel()} vs {numel}"
    assert t.storage_offset() == 0

    if sys.byteorder == "little":
        payload = ctypes.string_at(t.data_ptr(), numel * 4)
    else:
        payload = struct.pack(f"<{numel}{fmt_char}", *t.reshape(-1).tolist())
    assert len(payload) == numel * 4
    return dims, payload


def write_kbin(path: Path, entries: List[Tuple[str, int, torch.Tensor]]) -> List[Dict[str, object]]:
    """Write entries to KBIN0001 format and return manifest metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, object]] = []
    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(entries)))
        for name, dtype_code, tensor in entries:
            name_bytes = name.encode("utf-8")
            dims, payload = _tensor_to_le_bytes(tensor, dtype_code)
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<II", dtype_code, len(dims)))
            if dims:
                f.write(struct.pack(f"<{len(dims)}I", *dims))
            f.write(payload)
            manifest.append(
                {
                    "name": name,
                    "dtype": "f32" if dtype_code == DTYPE_F32 else "i32",
                    "dtype_code": dtype_code,
                    "shape": dims,
                    "numel": math.prod(dims) if dims else 1,
                    "bytes": len(payload),
                }
            )
    return manifest


def read_kbin(path: Path) -> Dict[str, Tuple[int, List[int], torch.Tensor]]:
    """Read and validate a KBIN0001 binary file back into CPU tensors."""
    data = path.read_bytes()
    pos = 0
    if data[:8] != MAGIC:
        raise ValueError(f"Bad KBIN magic: {data[:8]!r}")
    pos += 8
    (n_tensors,) = struct.unpack_from("<I", data, pos)
    pos += 4

    out: Dict[str, Tuple[int, List[int], torch.Tensor]] = {}
    for _ in range(n_tensors):
        (name_len,) = struct.unpack_from("<I", data, pos)
        pos += 4
        name = data[pos : pos + name_len].decode("utf-8")
        pos += name_len
        dtype_code, ndim = struct.unpack_from("<II", data, pos)
        pos += 8
        dims = list(struct.unpack_from(f"<{ndim}I", data, pos)) if ndim else []
        pos += 4 * ndim
        numel = math.prod(dims) if dims else 1
        nbytes = numel * 4
        raw = data[pos : pos + nbytes]
        if len(raw) != nbytes:
            raise ValueError(f"Truncated payload for {name}: got {len(raw)}, expected {nbytes}")
        pos += nbytes
        if dtype_code == DTYPE_F32:
            if sys.byteorder == "little":
                t = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone().reshape(dims)
            else:
                vals = struct.unpack(f"<{numel}f", raw)
                t = torch.tensor(vals, dtype=torch.float32).reshape(dims)
        elif dtype_code == DTYPE_I32:
            if sys.byteorder == "little":
                t = torch.frombuffer(bytearray(raw), dtype=torch.int32).clone().reshape(dims)
            else:
                vals = struct.unpack(f"<{numel}i", raw)
                t = torch.tensor(vals, dtype=torch.int32).reshape(dims)
        else:
            raise ValueError(f"Unknown dtype_code {dtype_code} for {name}")
        out[name] = (dtype_code, dims, t)

    if pos != len(data):
        raise ValueError(f"Trailing bytes in {path}: parsed {pos}, total {len(data)}")
    return out


def run_reference_export(out_dir: Path) -> Dict[str, object]:
    """Run deterministic CPU FP32 eval & train references and export artifacts."""
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    torch.manual_seed(SEED)

    cfg = mini_510m(dropout=0.0, pointer_dropout=0.0, sigreg="off")
    model = Kora510M(cfg).to(device="cpu", dtype=torch.float32)
    census = model.census()
    x, y = build_parity_batch()

    y_masked = y.masked_fill(y == BOS, IGNORE)
    valid = y_masked >= 0
    valid_denom = valid.sum().clamp_min(1).float()

    # ---- Eval forward reference (strict no_grad FP32) ----
    model.eval()
    with torch.no_grad():
        docs, rel, prev2, prev = document_layout(x, cfg.vocab)
        emb_out = model.emb(x)
        engram_mem = model.memory(prev2, prev, x)
        h_final_feat, feat_info = model.features(x, valid, taps=True)
        eval_loss, eval_info = model(x, y)

        # Verify model(x, y) and model.features(x, valid) agree identically.
        ptr_check = model.pointer(h_final_feat, x, prev2, prev, docs, y_masked)
        assert torch.equal(eval_info["pointer"]["pre_gate"], ptr_check["pre_gate"])
        assert torch.equal(eval_info["pointer"]["target_mass"], ptr_check["target_mass"])
        assert torch.equal(eval_info["pointer"]["enabled"], ptr_check["enabled"])
        assert torch.equal(eval_info["moe_counts"], feat_info["moe_counts"])
        assert torch.equal(eval_info["sem_counts"], feat_info["sem_counts"])

        ptr = eval_info["pointer"]
        eval_mix_nll = eval_info["mix"].sum() / valid_denom
        eval_base_nll = eval_info["base"].sum() / valid_denom
        eval_z_loss = eval_info["z_loss"].sum() / valid_denom

    # ---- Train forward reference (training=True, dropout=0.0, exercises z_loss + base_anchor) ----
    model.train()
    torch.manual_seed(SEED + 1)
    train_h_feat, train_feat_info = model.features(x, valid)
    train_loss, train_info = model(x, y)
    with torch.no_grad():
        train_ptr = train_info["pointer"]
        train_mix_nll = train_info["mix"].sum() / valid_denom
        train_base_nll = train_info["base"].sum() / valid_denom
        train_z_loss = train_info["z_loss"].sum() / valid_denom

        # Verify eval vs train forward parity (dropout=0.0, pointer_dropout=0.0, sigreg="off").
        h_eval_train_max_diff = float((train_h_feat.detach() - h_final_feat).abs().max().item())
        pre_gate_eval_train_max_diff = float(
            (train_ptr["pre_gate"].detach() - ptr["pre_gate"]).abs().max().item()
        )
        mass_eval_train_max_diff = float(
            (train_ptr["target_mass"].detach() - ptr["target_mass"]).abs().max().item()
        )
        mix_eval_train_diff = float((train_mix_nll - eval_mix_nll).abs().item())
        base_eval_train_diff = float((train_base_nll - eval_base_nll).abs().item())
        loss_z_consistency = float(
            ((train_loss.detach() - eval_loss) - train_z_loss).abs().item()
        )
        assert h_eval_train_max_diff == 0.0, f"Unexpected eval/train h_final diff: {h_eval_train_max_diff}"
        assert mix_eval_train_diff == 0.0, f"Unexpected eval/train mix_nll diff: {mix_eval_train_diff}"
        assert base_eval_train_diff == 0.0, f"Unexpected eval/train base_nll diff: {base_eval_train_diff}"
        assert float(eval_z_loss.item()) == 0.0, "Expected zero z_loss in eval mode"
        assert float(train_z_loss.item()) > 0.0, "Expected positive z_loss in train mode"
        assert loss_z_consistency < 1e-6, f"train_loss - eval_loss != train_z_loss: {loss_z_consistency}"

    # Verify all target subsystems were actively exercised.
    assert float(ptr["target_mass"].sum().item()) > 0.0, "DualCopyDoc target_mass must be nonzero"
    assert float(ptr["lift"].abs().max().item()) > 0.0, "Witness lift must be nonzero"
    assert float(eval_info["moe_counts"].sum().item()) > 0.0, "MoE routing must be active"
    assert float(eval_info["sem_counts"].sum().item()) > 0.0, "SharedSemBank routing must be active"

    # Switch back to eval and clear any autograd state before exporting clean state_dict.
    model.eval()
    model.zero_grad(set_to_none=True)

    param_names = {name for name, _ in model.named_parameters()}
    entries: List[Tuple[str, int, torch.Tensor]] = []
    weights_summary: List[Dict[str, object]] = []

    for name, tensor in model.state_dict().items():
        t_cpu = tensor.detach().cpu().to(torch.float32).contiguous()
        entries.append((f"weight:{name}", DTYPE_F32, t_cpu))
        weights_summary.append(
            {
                "name": name,
                "kbin_name": f"weight:{name}",
                "kind": "parameter" if name in param_names else "buffer",
                "dtype": "f32",
                "shape": [int(d) for d in t_cpu.shape],
                "numel": int(t_cpu.numel()),
            }
        )

    # Inputs (i32)
    entries.extend(
        [
            ("input:x", DTYPE_I32, x),
            ("input:y", DTYPE_I32, y),
        ]
    )

    # Eval reference outputs & intermediates
    entries.extend(
        [
            ("ref:emb_out", DTYPE_F32, emb_out),
            ("ref:engram_mem", DTYPE_F32, engram_mem),
            ("ref:h_final", DTYPE_F32, h_final_feat),
            ("ref:taps", DTYPE_F32, feat_info["taps"]),
            ("ref:ptr_pre_gate", DTYPE_F32, ptr["pre_gate"]),
            ("ref:ptr_target_mass", DTYPE_F32, ptr["target_mass"]),
            ("ref:ptr_enabled", DTYPE_F32, ptr["enabled"].to(torch.float32)),
            ("ref:ptr_gate_logit", DTYPE_F32, ptr["gate_logit"]),
            ("ref:ptr_lam", DTYPE_F32, ptr["lam"]),
            ("ref:ptr_lift", DTYPE_F32, ptr["lift"]),
            ("ref:ptr_pi0", DTYPE_F32, ptr["pi0"]),
            ("ref:mix_nll", DTYPE_F32, eval_mix_nll),
            ("ref:base_nll", DTYPE_F32, eval_base_nll),
            ("ref:mix_per_tok", DTYPE_F32, eval_info["mix"]),
            ("ref:base_per_tok", DTYPE_F32, eval_info["base"]),
            ("ref:eval_loss", DTYPE_F32, eval_loss),
            ("ref:moe_counts", DTYPE_F32, eval_info["moe_counts"]),
            ("ref:sem_counts", DTYPE_F32, eval_info["sem_counts"]),
            ("ref:sem_gate_sums", DTYPE_F32, eval_info["sem_gate_sums"]),
            ("ref:docs", DTYPE_I32, docs),
            ("ref:rel", DTYPE_I32, rel),
            ("ref:prev", DTYPE_I32, prev),
            ("ref:prev2", DTYPE_I32, prev2),
            ("ref:valid", DTYPE_I32, valid.to(torch.int32)),
        ]
    )

    # Train reference outputs (training=True, dropout=0.0 -> exercises z_loss + base_anchor)
    entries.extend(
        [
            ("ref:train_h_final", DTYPE_F32, train_h_feat.detach()),
            ("ref:train_ptr_pre_gate", DTYPE_F32, train_ptr["pre_gate"].detach()),
            ("ref:train_ptr_target_mass", DTYPE_F32, train_ptr["target_mass"].detach()),
            ("ref:train_ptr_enabled", DTYPE_F32, train_ptr["enabled"].to(torch.float32)),
            ("ref:train_mix_nll", DTYPE_F32, train_mix_nll),
            ("ref:train_base_nll", DTYPE_F32, train_base_nll),
            ("ref:train_z_loss", DTYPE_F32, train_z_loss),
            ("ref:train_z_loss_per_tok", DTYPE_F32, train_info["z_loss"].detach()),
            ("ref:train_loss", DTYPE_F32, train_loss.detach()),
            ("ref:train_moe_counts", DTYPE_F32, train_info["moe_counts"].detach()),
            ("ref:train_sem_counts", DTYPE_F32, train_info["sem_counts"].detach()),
        ]
    )

    kbin_path = out_dir / "mini_510m_ref.kbin"
    json_path = out_dir / "mini_510m_ref.json"
    manifest = write_kbin(kbin_path, entries)

    # Round-trip bit-exact verification of the exported KBIN file.
    loaded = read_kbin(kbin_path)
    assert len(loaded) == len(entries)
    for name, dtype_code, orig in entries:
        l_dtype, l_dims, l_tensor = loaded[name]
        assert l_dtype == dtype_code, f"dtype mismatch for {name}"
        expected = orig.detach().cpu().to(torch.float32 if dtype_code == DTYPE_F32 else torch.int32)
        assert l_dims == [int(d) for d in expected.shape], f"shape mismatch for {name}"
        assert torch.equal(l_tensor, expected), f"bit-exact mismatch for {name}"

    kbin_sha256 = hashlib.sha256(kbin_path.read_bytes()).hexdigest()
    enabled_f = ptr["enabled"].to(torch.float32)
    enabled_bool = ptr["enabled"].bool()
    valid_and_enabled = valid & enabled_bool

    summary = {
        "format": "KBIN0001",
        "kbin_file": kbin_path.name,
        "kbin_bytes": kbin_path.stat().st_size,
        "kbin_sha256": kbin_sha256,
        "torch_version": torch.__version__,
        "seed": SEED,
        "config": asdict(cfg),
        "census": {
            "stored": int(census["stored"]),
            "active": int(census["active"]),
            "inactive": int(census["inactive"]),
            "parameter_tensors": int(census["tensors"]),
            "state_dict_tensors": len(weights_summary),
            "buffer_tensors": len(weights_summary) - int(census["tensors"]),
            "by_group": {k: int(v) for k, v in census["by_group"].items()},
        },
        "kbin_tensor_count": len(entries),
        "batch": {
            "shape": [int(x.size(0)), int(x.size(1))],
            "bos_id": BOS,
            "vocab": cfg.vocab,
            "bos_positions": [
                [i for i, tok in enumerate(row) if tok == BOS] for row in x.tolist()
            ],
            "valid_target_count": int(valid.sum().item()),
            "total_positions": int(x.numel()),
            "x": x.tolist(),
            "y": y.tolist(),
        },
        "eval_reference": {
            "mix_nll": float(eval_mix_nll.item()),
            "base_nll": float(eval_base_nll.item()),
            "z_loss_mean": float(eval_z_loss.item()),
            "total_loss": float(eval_loss.item()),
            "note": "In Kora510M.forward, eval_loss = mix_nll + base_anchor(0.08) * base_nll with z_loss=0.0.",
            "emb_out_l2_norm": float(emb_out.norm().item()),
            "engram_mem_l2_norm": float(engram_mem.norm().item()),
            "h_final_l2_norm": float(h_final_feat.norm().item()),
            "h_final_mean": float(h_final_feat.mean().item()),
            "h_final_std": float(h_final_feat.std(unbiased=False).item()),
            "ptr_pre_gate_mean": float(ptr["pre_gate"].mean().item()),
            "ptr_pre_gate_min": float(ptr["pre_gate"].min().item()),
            "ptr_pre_gate_max": float(ptr["pre_gate"].max().item()),
            "ptr_gate_logit_mean": float(ptr["gate_logit"].mean().item()),
            "ptr_lam_mean": float(ptr["lam"].mean().item()),
            "ptr_target_mass_mean": float(ptr["target_mass"].mean().item()),
            "ptr_target_mass_mean_valid_enabled": float(
                ptr["target_mass"][valid_and_enabled].mean().item()
            ),
            "ptr_target_mass_max": float(ptr["target_mass"].max().item()),
            "ptr_target_mass_nonzero_count": int((ptr["target_mass"] > 0.0).sum().item()),
            "ptr_enabled_sum": float(enabled_f.sum().item()),
            "ptr_enabled_mean": float(enabled_f.mean().item()),
            "ptr_lift_mean": float(ptr["lift"].mean().item()),
            "ptr_lift_min": float(ptr["lift"].min().item()),
            "ptr_lift_max": float(ptr["lift"].max().item()),
            "ptr_lift_abs_max": float(ptr["lift"].abs().max().item()),
            "ptr_pi0_mean": float(ptr["pi0"].mean().item()),
            "moe_counts": eval_info["moe_counts"].tolist(),
            "sem_counts": eval_info["sem_counts"].tolist(),
            "sem_gate_sums": eval_info["sem_gate_sums"].tolist(),
        },
        "train_reference": {
            "mix_nll": float(train_mix_nll.item()),
            "base_nll": float(train_base_nll.item()),
            "z_loss_mean": float(train_z_loss.item()),
            "total_loss": float(train_loss.detach().item()),
            "note": "In Kora510M.forward with training=True and dropout=0.0, train_loss = mix_nll + base_anchor(0.08) * base_nll + z_loss_mean.",
            "h_final_l2_norm": float(train_h_feat.detach().norm().item()),
            "eval_vs_train_max_abs_diff": {
                "h_final": h_eval_train_max_diff,
                "ptr_pre_gate": pre_gate_eval_train_max_diff,
                "ptr_target_mass": mass_eval_train_max_diff,
                "mix_nll": mix_eval_train_diff,
                "base_nll": base_eval_train_diff,
                "loss_minus_eval_minus_z_loss": loss_z_consistency,
            },
        },
        "weights": weights_summary,
        "kbin_tensors": manifest,
    }

    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export CPU FP32 Kora mini_510m parity reference weights and activations."
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Run deterministic CPU FP32 forward passes and write KBIN0001 + JSON artifacts.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "artifacts",
        help="Output directory for mini_510m_ref.kbin and mini_510m_ref.json.",
    )
    args = parser.parse_args()

    if not args.export:
        parser.print_help()
        return 0

    summary = run_reference_export(args.out_dir)
    ev = summary["eval_reference"]
    tr = summary["train_reference"]
    cen = summary["census"]
    print(
        f"Exported {summary['kbin_tensor_count']} tensors "
        f"({summary['kbin_bytes']} bytes, sha256={summary['kbin_sha256'][:12]})"
    )
    print(
        f"Census: stored={cen['stored']}, active={cen['active']}, "
        f"inactive={cen['inactive']} "
        f"(params={cen['parameter_tensors']}, state_dict={cen['state_dict_tensors']})"
    )
    print(
        f"Eval : mix_nll={ev['mix_nll']:.8f}, base_nll={ev['base_nll']:.8f}, "
        f"eval_loss={ev['total_loss']:.8f}, h_final_l2={ev['h_final_l2_norm']:.8f}, "
        f"ptr_mass_mean={ev['ptr_target_mass_mean']:.8f}, "
        f"ptr_lift_abs_max={ev['ptr_lift_abs_max']:.8f}"
    )
    print(
        f"Train: mix_nll={tr['mix_nll']:.8f}, base_nll={tr['base_nll']:.8f}, "
        f"z_loss={tr['z_loss_mean']:.8f}, train_loss={tr['total_loss']:.8f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
