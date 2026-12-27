"""Export deterministic KBIN0001 mini V_Stack and KoraFlash/MTP CPU references.

Run with the CPU-only Python environment and --export. The original mini_510m
archive supplies the frozen teacher activations, token IDs and tied vocabulary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import MethodType
from unittest.mock import patch

os.environ.update(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
                  OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
sys.dont_write_bytecode = True

import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(2)
if torch.version.cuda is not None or torch.version.hip is not None:
    raise RuntimeError("Use the CPU-only PyTorch environment for this reference.")

from check_burn_parity_cpu import (
    BOS, IGNORE, DTYPE_F32, DTYPE_I32, MAGIC, ROOT_DIR, SEED,
    build_parity_batch, mini_510m, read_kbin, write_kbin,
)

sys.path[:0] = [str(ROOT_DIR.parent / name) for name in ("kora_510m_posttrain", "kora_scale_arena")]
import model_510m as prod
from koraflash import KoraFlash
from stage2_koraflash_mtp import eligible
try:
    import scale_model as arena
except ImportError:
    arena = None


ARTIFACTS = ROOT_DIR / "artifacts"
CPU = dict(device="cpu", dtype=torch.float32)


@dataclass(frozen=True)
class BlockShape:
    """FrontierBlock replaces ff per layer. Arena Config fixes L=12 and V=16384."""

    d: int
    heads: int
    kv: int
    head: int
    layers: int
    ff: int


class MiniVStack(nn.Module):
    """MicroOvertrain's direct V_Stack path with the five-layer Burn mini topology."""

    def __init__(self, c):
        super().__init__()
        self.c = c

        # Match the independent initialization streams in MicroOvertrain.__init__.
        def reseed(delta):
            torch.random.default_generator.manual_seed(SEED + delta)

        reseed(0)
        self.emb = nn.Embedding(c.vocab, c.d)
        nn.init.normal_(self.emb.weight, std=0.02)
        reseed(101)
        self.memory = arena.V3DualBandStatic(c)
        reseed(213)
        self.bank = arena.semantic.SharedSemBank(c, "xor")
        reseed(214)
        self.semantic = nn.ModuleDict({str(i): arena.V2Semantic(c, "xor") for i in c.readers})
        reseed(88900)
        std = 0.02 / math.sqrt(2 * c.layers)
        for reader in self.semantic.values():
            nn.init.normal_(reader.out.weight, std=std)
        reseed(317)
        self.pointer = arena.V5DualCopyDoc(c)
        reseed(911)
        self.depth = nn.ModuleDict({str(i): arena.V4DepthRoute(c, i) for i in range(1, c.layers)})
        for route in self.depth.values():
            nn.init.constant_(route.identity_logit, 2.2)
            nn.init.constant_(route.value_logits, -1.5)
        self.backout_lam = nn.Parameter(torch.zeros(3))
        self.backout_beta = nn.Parameter(torch.tensor(0.6))
        self.final = arena.core.norm(c.d)
        self.layers = nn.ModuleList()
        shape = BlockShape(c.d, c.heads, c.kv, c.head, c.layers, c.ff)
        # KoraConfig::with_vstack applies the 12-entry V1 table only at d=256, L=12.
        self.widths = [c.shared if i in c.sites else c.ff for i in range(c.layers)]
        for i, width in enumerate(self.widths):
            reseed(2000 + i)
            block = arena.frontier.FrontierBlock(shape, width, width, partial=True)
            if i in c.sites:
                reseed(79003 + i)
                block.experts = arena.ScaleExperts(c.d, c.d, std)
            block.attention = MethodType(arena._v4_block_attention, block)
            self.layers.append(block)
        phase = torch.arange(c.context, dtype=torch.float32)[:, None] * (
            c.theta ** (-torch.arange(0, c.head, 2, dtype=torch.float32) / c.head))
        self.register_buffer("rope", torch.stack((phase.cos(), phase.sin())), persistent=False)
        self.register_buffer("anchor_buf", torch.tensor(c.base_anchor), persistent=False)

    def forward(self, x, y, *, mean_write=False):
        """Use arena modules for both streams, collecting Burn's valid-target counts."""
        c = self.c
        labels = y.masked_fill(y == BOS, IGNORE)
        valid = labels >= 0
        docs, rel, prev2, prev = prod.document_layout(x, c.vocab)
        allowed = arena.core.document_mask(docs)
        rope = tuple(v[rel].unsqueeze(-2) for v in self.rope.unbind())
        emb = self.emb(x)
        streams = arena.frontier.seed_streams(emb)
        mem = self.memory(prev2, prev, x)
        anchors, routes, semantic, gate_sums = [], [], [], []
        values = None
        for i, block in enumerate(self.layers):
            before = arena.frontier.read_streams(streams)
            route = self.depth[str(i)] if i else None
            if route is not None:
                h, _ = route(before, torch.stack(anchors, -2))
                streams = streams + (h - before).unsqueeze(-2)
            # V4 reads only previous checkpoints. Capture the pre-route state.
            if i in c.anchors:
                anchors.append(F.rms_norm(before, (c.d,), eps=prod.EPS))
            if i in c.static_layers:
                h = arena.frontier.read_streams(streams)
                streams = self.memory.inject_streams(streams, h, mem, c.static_layers.index(i))
            if i in c.readers:
                reader, info = self.semantic[str(i)], {}
                h = arena.frontier.read_streams(streams)
                if mean_write:
                    # Diagnostic only. Isolate the effect of using a shared V2 delta.
                    streams = streams + (reader(h, info, self.bank) - h).unsqueeze(-2)
                else:
                    streams = reader.forward_streams(streams, h, info, self.bank)
                counts, _ = reader.usage(info["slots"], valid)
                semantic.append(torch.stack(counts))
                gate_sums.append((info["gate"] * valid).sum())
            streams, values, detail = block(streams, rope, allowed, None, i, values, route, rel)
            if detail is not None:
                routes.append(arena.dispatch.histogram(detail["ids"], c.experts, valid).float())

        taps = torch.stack(anchors, -2)
        a, b = streams.unbind(-2)
        h = self.backout_beta * a + (1 - self.backout_beta) * b
        rho = (h.square().mean(-1, keepdim=True) + prod.EPS).sqrt()
        h = self.final(h - rho * (self.backout_lam[:, None] * taps[..., 1:4, :]).sum(-2))
        ptr = self.pointer(h, x, prev2, prev, allowed, None)
        mix, base, z = arena.core.likelihood(
            h, self.emb.weight, labels, ptr, c.chunk_tokens, z_loss=c.z_loss if self.training else 0.0)
        n = valid.sum().clamp_min(1)
        loss = (mix + z).sum() / n + self.anchor_buf * (base.sum() / n)
        return dict(
            docs=docs, rel=rel, prev2=prev2, prev=prev, valid=valid.int(),
            emb_out=emb, engram_mem=mem, taps=taps, h_final=h,
            moe_counts=torch.stack(routes), sem_counts=torch.stack(semantic),
            sem_gate_sums=torch.stack(gate_sums), ptr_enabled=ptr["enabled"].float(),
            ptr_pre_gate=ptr["pre_gate"], ptr_target_mass=ptr["target_mass"],
            ptr_gate_logit=ptr["gate_logit"], ptr_lam=ptr["lam"], ptr_pi0=ptr["pi0"],
            ptr_lift=ptr["lift"], mix_per_tok=mix, base_per_tok=base, z_loss_per_tok=z,
            mix_nll=mix.sum() / n, base_nll=base.sum() / n, z_loss=z.sum() / n, loss=loss,
        )


def vstack_name(name):
    """Translate only extension parameters. Standard keys keep the 510M layout."""
    if name.startswith("memory.gates."):
        return name.replace("memory.gates.", "memory.v3.band_gates.")
    if name in ("memory.gate_m", "memory.stream_scale"):
        return name.replace("memory.", "memory.v3.")
    if name.startswith("semantic."):
        prefix, site, key = name.split(".", 2)
        if key in ("read_w", "gate_ctx.weight", "gate_r", "w_sharp", "gate_b", "stream_scale"):
            return f"{prefix}.{site}.v2.{key}"
    if name in ("pointer.w_ver", "pointer.w_agr", "pointer.v_gate", "pointer.v_mix",
                "pointer.v_agr_gate"):
        return name.replace("pointer.", "pointer.v5.")
    return name


def vstack_state(model):
    state = {vstack_name(k): v for k, v in model.state_dict().items()}
    assert len(state) == len(model.state_dict())
    # collect_pytorch_weights emits V5's scalar as a one-element vector.
    state["pointer.v5.v_agr_gate"] = state["pointer.v5.v_agr_gate"].reshape(1)
    # Burn still unconditionally loads the original gates and reader gains.
    # Use genuine, independently seeded 510M parameters for these unused slots.
    torch.random.default_generator.manual_seed(SEED)
    base = prod.Kora510M(model.c).to(**CPU).state_dict()
    unused = sorted(base.keys() - state.keys())
    expected = [f"memory.gates.{i}.{p}" for i in range(len(model.c.static_layers))
                for p in ("weight", "bias")]
    expected += [f"semantic.{i}.{p}" for i in model.c.readers
                 for p in ("read.weight", "gate.weight", "gate.bias")]
    assert unused == sorted(expected), unused
    for key in unused:
        state[key] = base[key]
    for key, tensor in base.items():
        assert state[key].shape == tensor.shape, key
    return state, unused


def save_archive(path, c, model, state, inputs, refs, details):
    """Reuse the original KBIN codec. Verify raw bits, including signed zeros."""
    data = {f"weight:{k}": t for k, t in state.items()}
    # Keep derived nonpersistent buffers separate from state_dict and Burn weights.
    data.update({f"buffer:{k}": t for k, t in model.named_buffers() if k not in state})
    data.update({f"input:{k}": t for k, t in inputs.items()})
    data.update({f"ref:{k}": t for k, t in refs.items()})
    entries = []
    for key, tensor in data.items():
        assert tensor.device.type == "cpu", key
        if tensor.dtype == torch.float32:
            assert torch.isfinite(tensor).all(), key
            code = DTYPE_F32
        else:
            assert tensor.dtype in (torch.int32, torch.int64), key
            assert torch.equal(tensor, tensor.int().long()), key
            code = DTYPE_I32
        entries.append((key, code, tensor))

    manifest = write_kbin(path, entries)
    loaded = read_kbin(path)
    assert list(loaded) == list(data), "KBIN key order or count mismatch"
    for key, code, orig in entries:
        dtype, shape, value = loaded[key]
        assert (dtype, shape) == (code, list(orig.shape)), key
        bits = orig.detach().contiguous().view(torch.int32) if code == DTYPE_F32 else orig.int()
        assert torch.equal(value.view(torch.int32), bits), f"KBIN payload mismatch for {key}"

    summary = dict(
        format=MAGIC.decode(), kbin_file=path.name, kbin_bytes=path.stat().st_size,
        kbin_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), kbin_tensor_count=len(entries),
        bit_exact_round_trip=True, seed=SEED, torch_version=torch.__version__, device="cpu",
        dtype="float32", threads=torch.get_num_threads(), config=asdict(c),
        batch=dict(shape=list(inputs["x"].shape), bos_id=BOS,
                   bos_positions=[row.eq(BOS).nonzero().flatten().tolist() for row in inputs["x"]],
                   valid_target_count=int((inputs["y"] != BOS).sum())),
        census=dict(parameter_tensors=len(list(model.parameters())),
                    parameters=sum(p.numel() for p in model.parameters()),
                    persistent_buffers=len(model.state_dict()) - len(list(model.parameters())),
                    nonpersistent_buffers=sum(k.startswith("buffer:") for k in data),
                    weight_entries=len(state)),
        **details, kbin_tensors=manifest,
    )
    path.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def export_vstack(out_dir, c, x, y):
    if arena is None:
        raise RuntimeError(
            "V_Stack export requires the local kora_scale_arena/scale_model.py reference; "
            "pass --only koraflash to export Stage 2 KoraFlash/MTP without it."
        )
    # The arena hardcodes its vocabulary, value-anchor schedule and expert dimensions.
    # Limit these overrides to this export and restore the original module globals.
    # Grad mode with frozen parameters bypasses the arena's FP64 CPU inference paths.
    with (patch.multiple(arena.core, V=c.vocab, BOS=BOS, MISSING=c.vocab),
          patch.multiple(arena, V4_ANCHOR_LAYERS=c.anchors[:3], EXPERTS=c.experts,
                         WIDTH=c.expert_width), torch.enable_grad()):
        model = MiniVStack(c).to(**CPU).requires_grad_(False)
        ev = model.eval()(x, y)
        shared = model(x, y, mean_write=True)
        tr = model.train()(x, y)
        model.eval()
    n = int(ev["valid"].sum())
    for key in ev.keys() - {"loss", "z_loss", "z_loss_per_tok"}:
        assert torch.equal(ev[key], tr[key]), f"eval/train mismatch for {key}"
    assert ev["z_loss"] == 0 and tr["z_loss"] > 0
    assert abs(float(tr["loss"] - ev["loss"] - tr["z_loss"])) < 1e-6
    assert (ev["moe_counts"].sum(-1) == c.top_k * n).all()
    assert (ev["sem_counts"].sum(-1) == 4 * n).all()
    assert torch.equal(ev["ptr_enabled"].bool(), x != BOS)
    assert ev["ptr_target_mass"].sum() > 0 and ev["ptr_lift"].abs().max() > 0
    state, unused = vstack_state(model)
    for i, count in ((2, 2), (3, 3), (4, 3)):
        assert state[f"depth.{i}.value_anchor_logits"].shape == (c.kv, count)

    def losses(out):
        return dict(mix_nll=out["mix_nll"].item(), base_nll=out["base_nll"].item(),
                    z_loss_mean=out["z_loss"].item(), total_loss=out["loss"].item())

    notes = {
        "mini": "Use Full with vstack=true, kv=2, mem=32, enable_e2_sigreg=false. "
                "The stock Rust mini has kv=1 and mem=16. The arena uses BOS=16384, missing=16385 "
                "and V+1 embedding rows. This mini uses BOS=0, missing=128 and 128 tied rows.",
        "arena_25m": "Outside the mini, Python uses theta=50000, MoE at L2..9 and 16384 output "
                      "classes (BOS input row excluded). Burn's arena_25m uses theta=10000, "
                      "MoE at L2..11 and 16385 output classes. Both mini paths use theta=500000.",
        "precision": "Arena no-grad CPU inference can accumulate attention and expert projections "
                     "in FP64. This export freezes parameters with grad mode enabled for V_Stack "
                     "to keep every floating-point operation in FP32, as in Burn with AMP off.",
        "V1": "The arena defines V1_DIRECT_WIDTHS for 12 layers only. Full V_Stack reduces L1 "
              "from 448 to 443 and folds post-norm gains at L3/4/5/6/11 by 42/142/141/6/101. "
              "Burn uses the unadjusted table only at d=256, L=12. Its five-layer mini uses "
              "ff/ff/shared/shared/shared and full post-norm gains. No 12-layer pyramid is exercised.",
        "V2": "Python forward_streams adds 0.35*sigmoid(scale[s])*RMS(stream[s])*scaled_y per stream. "
              "The inspected Burn reader uses 0.35*mean(sigmoid(scale))*RMS(h) and broadcasts "
              "one delta to both streams. Arena CPU eval also resolves near ties within 2^-15 "
              "by slot, whereas Burn uses top-k. Counts have axes [reader, i_or_j, head, side].",
        "V3": "Both use 5 bigram, 2 trigram and 1 skip2 slices (40+24 channels). Python rereads "
              "0.6*s0+0.4*s1 after adding the depth delta. Burn can reuse routed h directly, "
              "which can change FP32 rounding. The band gates are [2,64] in PyTorch orientation.",
        "V4": "Mini value anchors use the first three depth sites [0,1,2], replacing arena [0,3,6]. "
              "Both route before appending the current hidden anchor. The mini backs out taps 1:4 "
              "of five, whereas arena uses 1: of four. Python lerp and Burn's explicit weighted "
              "sum can round differently. value_anchor_logits uses [KV, anchor_count].",
        "V5": "Bilinear terms agree. Python sums mixed attention over matching sources, while Burn "
              "mixes two head masses. Witness uses max(current_legal-1,0) vs previous_legal "
              "(equivalent on hits here). Burn also clamps peaks to +/-1e4. v_agr_gate is "
              "exported as [1] to match Burn's writer, other scalar priors retain rank zero.",
        "state": "Burn loads base memory gates and semantic read/gate even with V3/V2 enabled. "
                 "Unused slots come from a seeded production mini. Arena extension keys are mapped "
                 "to memory.v3.*, semantic.<site>.v2.* and pointer.v5.*. Transpose linear matrices "
                 "and the last two expert axes on load. buffer:* holds nonpersistent tensors.",
        "loss": "Both use ConfidenceGuard, base_anchor=0.08 and train-only z_loss=1e-4. "
                "Arena reduces mix+z together and uses log_softmax. Burn accumulates separate "
                "chunk sums and uses a shared log normalizer. Small FP32 differences are expected.",
    }
    keys = ("h_final", "ptr_pre_gate", "ptr_target_mass", "mix_nll", "base_nll",
            "moe_counts", "sem_counts")
    details = dict(
        arm="V_Stack", layer_ff_widths=model.widths, arena_v1_direct_widths=arena.V1_DIRECT_WIDTHS,
        rust_config_overrides=dict(vstack=True, kv=c.kv, mem=c.mem, enable_e2_sigreg=False),
        value_anchor_layers=c.anchors[:3], loader_only_weights=unused, rust_vs_python=notes,
        eval_reference=losses(ev), train_reference=losses(tr),
        v2_mean_write_diagnostic=dict(
            method="Python ablation only. Replace forward_streams with the scalar reader delta.",
            max_abs_diff={k: float((ev[k] - shared[k]).abs().max()) for k in keys}),
    )
    refs = {("eval_loss" if k == "loss" else k): t for k, t in ev.items()}
    refs.update({f"train_{k}": tr[k] for k in (*keys, "ptr_enabled", "loss", "z_loss", "z_loss_per_tok")})
    return save_archive(out_dir / "mini_vstack_ref.kbin", c, model, state, dict(x=x, y=y), refs, details)


@torch.no_grad()
def export_posttrain(out_dir, c, source, source_path):
    c = replace(c, enable_mtp=True)
    x, y = source["input:x"].long(), source["input:y"].long()
    docs, rel, _, _ = prod.document_layout(x, c.vocab)
    weight = source["weight:emb.weight"]
    taps, h, emb = (source[f"ref:{k}"] for k in ("taps", "h_final", "emb_out"))
    assert torch.equal(docs, source["ref:docs"]) and torch.equal(rel, source["ref:rel"])
    assert weight.shape == (c.vocab, c.d) and torch.equal(emb, F.embedding(x, weight))
    assert h.shape == emb.shape and taps.shape == (*x.shape, 5, c.d)
    assert all(t.dtype == torch.float32 for t in (weight, h, emb, taps))
    torch.random.default_generator.manual_seed(SEED)
    flash = KoraFlash(c).to(**CPU).eval()
    mtp = prod.MTP(c).to(**CPU).eval()
    model = nn.ModuleDict(dict(flash=flash, mtp=mtp))
    info = dict(taps=taps, rel=rel)
    anchors = eligible(x, y, info).nonzero()
    rows, cols = anchors.unbind(1)
    hist = flash.project(taps, rel)
    logits = flash(weight, x, info, rows, cols, projected=hist)
    assert logits.shape == (len(anchors), c.vocab) and len(anchors) > 0
    assert all(t.shape == (*x.shape, c.kv, c.head) for t in hist)
    assert torch.equal(logits, flash(weight, x, info, rows, cols))
    flash_ce = F.nll_loss(logits.log_softmax(-1), y[rows, cols])

    layout = prod.attention_layout(docs, use_flex=False, training=False)
    hidden = mtp(h, emb, rel, flash.angles(rel), layout)
    valid = (rel >= 1) & (y != BOS) & (y != IGNORE)
    targets = y.masked_fill(~valid, IGNORE)
    ce = prod.flash.FusedLinearCopyCE(c.chunk_tokens, use_triton=False)
    mtp_ce = ce(hidden, weight, targets, z_loss=0.0)["loss"]
    torch.testing.assert_close(mtp_ce, F.cross_entropy(F.linear(hidden[valid], weight), y[valid]),
                               atol=1e-6, rtol=0.0)
    state = {"emb.weight": weight, **model.state_dict()}
    refs = dict(taps=taps, h_final=h, emb_out=emb, docs=docs, rel=rel,
                hist_k=hist[0], hist_v=hist[1], draft_logits=logits, flash_ce_loss=flash_ce,
                mtp_hidden=hidden, mtp_valid=valid.int(), mtp_ce_loss=mtp_ce)
    details = dict(
        teacher=dict(file=source_path.name, sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                     kv=source["weight:layers.0.kv.weight"].size(0) // (2 * c.head),
                     mem=source["weight:memory.tables.0.weight"].size(1) * 4),
        rust_config_overrides=dict(kv=c.kv, mem=c.mem, enable_e2_sigreg=False),
        flash=flash.metadata(), mtp_parameters=sum(p.numel() for p in mtp.parameters()),
        eval_reference=dict(flash_ce_loss=flash_ce.item(), flash_anchors=len(anchors),
                            mtp_ce_loss=mtp_ce.item(), mtp_valid_targets=int(valid.sum())),
        rust_vs_python={
            "mini": "Both heads use kv=2, head_dim=32 versus kv=1 for the stock Rust mini. "
                    "The teacher's 64-channel taps, embeddings and hidden states are used unchanged.",
            "layout": "Split Python taps [B,T,5,d] on axis 2 for Burn's five [B,T,d] tensors. "
                      "Projected K/V stay [B,T,KV,head_dim]. Linear weights are [out,in] in KBIN "
                      "and [in,out] in Burn. final.weight maps to final_norm.gamma for each head. "
                      "Only linear weights transpose, never the slot or tied embedding tables.",
            "flash": "Both gather earlier history with lag <= rel, then allow both island rows. "
                     "PyTorch uses boolean SDPA masks and a context+1 RoPE table. Burn uses "
                     "explicit softmax with -1e9 bias and computes an extra position on demand. "
                     "All eligible anchors (x>5, y>5, rel>0) are in row-major order. Pure CE, "
                     "no KL, distillation, hints or Stage 2 loss multiplier.",
            "mtp": "Both fuse h[s-1] (zero at document starts) with emb[s] and apply causal "
                   "same-document attention. CE uses y[s] with rel>=1 and valid targets, "
                   "z_loss=0 and no mtp_weight. Burn gathers targets before masking, so keep "
                   "the original BOS IDs in input:y. PyTorch initializes fuse/q/kv/up uniformly "
                   "and Burn uses normal weights. Load the exported parameters for parity.",
        })
    return save_archive(out_dir / "mini_koraflash_ref.kbin", c, model, state,
                        dict(x=x, y=y, anchors=anchors), refs, details)


def run_reference_export(
    out_dir: Path,
    source_path: Path = ARTIFACTS / "mini_510m_ref.kbin",
    only: str = "all",
):
    torch.use_deterministic_algorithms(True)
    c = mini_510m(kv=2, mem=32, context=64, dropout=0.0, pointer_dropout=0.0, sigreg="off")
    source = {k: t for k, (_, _, t) in read_kbin(source_path).items()}
    x, y = build_parity_batch()
    for k, value in (("input:x", x), ("input:y", y)):
        if source[k].dtype != torch.int32 or not torch.equal(value, source[k]):
            raise ValueError(f"{source_path} does not contain the expected multi-BOS batch for {k}")
    out = []
    with torch.device("cpu"):
        if only in ("all", "vstack"):
            if arena is None and only == "all":
                print(
                    "NOTE: skipping mini_vstack_ref.kbin (local kora_scale_arena/scale_model.py not present)",
                    file=sys.stderr,
                )
            else:
                out.append(export_vstack(out_dir, c, x, y))
        if only in ("all", "koraflash"):
            out.append(export_posttrain(out_dir, c, source, source_path))
    return tuple(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Write and verify reference archives.")
    parser.add_argument(
        "--only",
        choices=("all", "vstack", "koraflash"),
        default="all",
        help="Select which reference fixture(s) to export (default: all available).",
    )
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS)
    parser.add_argument("--source", type=Path, default=ARTIFACTS / "mini_510m_ref.kbin")
    args = parser.parse_args()
    if not args.export:
        parser.print_help()
        return
    for summary in run_reference_export(args.out_dir, args.source, only=args.only):
        print(f"{summary['kbin_file']} verified {summary['kbin_tensor_count']} tensors, "
              f"{summary['kbin_bytes']} bytes, SHA256 {summary['kbin_sha256']}")
        for field in ("eval_reference", "train_reference", "v2_mean_write_diagnostic"):
            if field in summary:
                print(field, summary[field])


if __name__ == "__main__":
    main()
