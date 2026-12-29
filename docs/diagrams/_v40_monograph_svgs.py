"""Minimalist Cartesia/monograph SVGs matching Kora's unified visual language.

Architectural diagrams follow `_arch_core_svgs.py` (air-first monochrome stacked
frames, bottom-to-top token flow, muted GitHub accents, dot leaders).
Benchmark figures follow `_charts_readme_minimal_svgs.py` (seamless canvas,
1px hairline cards, unified KPI strip, diverging bars & paired-seed tracks,
no nested colored boxes).

Exports:
    build_v40_hybrid_loop_architecture(theme: str, rd=None) -> str
    build_v50_architecture(theme: str, rd=None) -> str
    build_v40_burn_benchmarks(theme: str, rd=None) -> str
    build_chinchilla_1gib_tournament(theme: str, rd=None) -> str
"""

from __future__ import annotations

from xml.sax.saxutils import escape

from _arch_core_svgs import THEMES as ARCH_THEMES
from _arch_core_svgs import _arch_caption, _arch_legend
from _arch_core_svgs import _header as _arch_header
from _arch_core_svgs import _leader as _arch_leader
from _arch_core_svgs import _pill as _arch_pill
from _arch_legacy_minimal_svgs import _stacked_frame
from _charts_readme_minimal_svgs import MINUS, MONO, _ChartSvg, _get_rd, _lin

# ---------------------------------------------------------------------------
# 1. Kora v4.0 Hybrid-Loop Architecture (Cartesia / _arch_core_svgs style)
# ---------------------------------------------------------------------------

V40_HYBRID_LOOP_DESC = (
    "Minimalist monograph schematic of the Kora v4.0 Hybrid-Loop architecture (3:1 Grouped Gated "
    "DeltaNet plus Global GQA and an iso-stored 2x recurrent core expanding 12 stored layers to 18 "
    "effective layers at 25.44M weights). Bottom concrete tokens including a BOS boundary feed "
    "Embedding, SkipHashEngram and Entry blocks (L0-L2) into a stacked 2x recurrent core (L3-L8) "
    "combining CanonConv to 3:1 Gated DeltaNet (SiLU-activated L2-normalized Q and K, Householder "
    "write strength beta in (0, 2), exact BOS state reset S_t = 0) with Global GQA (L3, L7), "
    "two-stream mHC2 residual rails, parallel Shared FFN and Top-2 MoE re-routed on Pass 2 via a "
    "learned Loop Cue, SharedSemBank and Multi-Anchor Value routes, exiting through L9-L11 into "
    "Linear plus DualCopyDoc and softmax while cutting live 4K FP32 KV cache by 57.5 to 74.4 percent."
)


def build_v40_hybrid_loop_architecture(theme: str, rd=None) -> str:
    """Build minimalist Cartesia-style Kora v4.0 Hybrid-Loop schematic."""
    c = ARCH_THEMES[theme]
    W, H = 1040, 742
    parts = _arch_header(
        W,
        H,
        f"kora-v40-arch-title-{theme}",
        f"kora-v40-arch-desc-{theme}",
        "Kora v4.0 Hybrid-Loop architecture",
        V40_HYBRID_LOOP_DESC,
        c,
    )

    _arch_caption(parts, c, "Kora v4.0 Hybrid-Loop · 3:1 DeltaNet + sparse MoE")
    cx = 488

    # Top Output Pill (exact match to kora_v30_decoder_block)
    _arch_pill(parts, c, cx - 175, 36, 350, 42, "Linear + DualCopyDoc + softmax", rx=13, fs=14)
    _arch_leader(
        parts,
        c,
        cx - 175,
        57,
        cx - 218,
        48,
        "Pointer copy mix",
        c["amber"],
        sub="(1 \u2212 \u03bb) P_vocab + \u03bb P_copy",
        align="end",
    )
    _arch_leader(
        parts,
        c,
        cx + 175,
        57,
        cx + 236,
        48,
        "4K live KV cache",
        c["green"],
        sub="\u221257.5% Loop \u00b7 \u221274.4% Hybrid",
        align="start",
    )

    # Exit blocks (L9-L11) between Recurrent Core and Output
    _arch_pill(parts, c, cx - 145, 98, 290, 32, "Exit blocks \u00b7 L9\u2013L11", stroke=c["stroke_mid"], rx=10, fs=12.5)
    parts.append(
        f'<line x1="{cx}" y1="98" x2="{cx}" y2="84" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>'
    )
    _arch_leader(
        parts,
        c,
        cx + 145,
        114,
        cx + 236,
        114,
        "O(1) KV state",
        c["text"],
        sub="32 KiB Arena \u00b7 64 KiB 510M",
        align="start",
        dot_color=c["green"],
    )

    # Stacked Recurrent Core Frame (L3-L8, 2x loop)
    bx, by, bw, bh = cx - 195, 166, 390, 316
    _stacked_frame(parts, c, bx, by, bw, bh, "\u00d72 loop", rx=20, dx=10, dy=8)

    # Exit arrow from core top to Exit pill
    parts.append(
        f'<line x1="{cx}" y1="{by}" x2="{cx}" y2="136" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>'
    )

    # External Pass-2 feedback loop on the right of the stacked frame (clean gap from card_back2)
    loop_x = bx + bw + 72
    cue_y, cue_h = by + 132, 30
    parts.append(
        f'<path d="M {bx + bw + 20:.1f} {by + 30:.1f} L {loop_x:.1f} {by + 30:.1f} '
        f'L {loop_x:.1f} {cue_y}" fill="none" stroke="{c["green"]}" stroke-width="1.45"/>'
    )
    parts.append(
        f'<path d="M {loop_x:.1f} {cue_y + cue_h} '
        f'L {loop_x:.1f} {by + bh - 28:.1f} L {bx + bw + 6:.1f} {by + bh - 28:.1f}" '
        f'fill="none" stroke="{c["green"]}" stroke-width="1.45" marker-end="url(#arr-green)"/>'
    )
    _arch_pill(
        parts,
        c,
        loop_x - 42,
        cue_y,
        84,
        cue_h,
        "+Loop Cue",
        stroke=c["green"],
        fill=c["green_fill"],
        txt_color=c["green"],
        rx=9,
        fs=11.5,
    )
    _arch_leader(
        parts,
        c,
        loop_x + 42,
        cue_y + cue_h / 2,
        loop_x + 70,
        cue_y + cue_h / 2,
        "2\u00d7 Recurrent core",
        c["green"],
        sub="18 eff. L \u00b7 fresh MoE",
        align="start",
    )

    # Entry arrow into core bottom
    parts.append(
        f'<line x1="{cx}" y1="510" x2="{cx}" y2="466" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>'
    )

    # Inside Recurrent Core (Bottom -> Top)
    # 1. Canon -> 3:1 Gated DeltaNet / Global GQA
    _arch_pill(
        parts,
        c,
        cx - 148,
        412,
        296,
        48,
        "Canon -> 3:1 Gated DeltaNet",
        stroke=c["blue"],
        fill=c["blue_fill"],
        rx=11,
        fs=13,
        sub="SiLU L2 Q/K \u00b7 \u03b2 \u2208 (0,2) \u00b7 L3,7 GQA",
    )
    parts.append(
        f'<line x1="{cx}" y1="412" x2="{cx}" y2="394" stroke="{c["arrow"]}" stroke-width="1.35" marker-end="url(#arr)"/>'
    )
    _arch_pill(parts, c, cx - 148, 356, 296, 32, "mHC2 mix & RMSNorm", stroke=c["stroke_mid"], rx=10, fs=12.5)

    # Two-stream residual skips around Attention (exact kora_v30_decoder_block style)
    rx1, rx2 = cx + 165, cx + 174
    parts.append(
        f'<path d="M {cx} 470 L {rx1} 470 L {rx1} 372 L {cx + 154} 372" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 476 L {rx2} 476 L {rx2} 366 L {cx + 154} 366" '
        f'fill="none" stroke="{c["stroke_mid"]}" stroke-width="1.25" stroke-dasharray="4 3"/>'
    )

    # Split into Parallel Shared FFN + Top-2 MoE
    parts.append(f'<line x1="{cx}" y1="356" x2="{cx}" y2="338" stroke="{c["arrow"]}" stroke-width="1.3"/>')
    parts.append(
        f'<path d="M {cx} 338 L {cx - 76} 338 L {cx - 76} 326" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 338 L {cx + 76} 338 L {cx + 76} 326" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.25" marker-end="url(#arr-amber)"/>'
    )
    _arch_pill(parts, c, cx - 148, 272, 140, 48, "Shared FFN", rx=11, fs=13, sub="ReLU\u00b2 dense")
    _arch_pill(
        parts,
        c,
        cx + 8,
        272,
        140,
        48,
        "Top-2 MoE",
        stroke=c["amber"],
        fill=c["amber_fill"],
        rx=11,
        fs=13,
        sub="2 of 12 \u00b7 ReLU\u00b2",
    )

    # Merge into upper mHC2 mix & norm
    parts.append(
        f'<path d="M {cx - 76} 272 L {cx - 76} 258 L {cx} 258 L {cx} 248" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx + 76} 272 L {cx + 76} 258 L {cx} 258" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.25"/>'
    )
    _arch_pill(parts, c, cx - 148, 212, 296, 32, "mHC2 mix & RMSNorm", stroke=c["stroke_mid"], rx=10, fs=12.5)
    parts.append(
        f'<path d="M {cx} 345 L {rx1} 345 L {rx1} 228 L {cx + 154} 228" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 350 L {rx2} 350 L {rx2} 222 L {cx + 154} 222" '
        f'fill="none" stroke="{c["stroke_mid"]}" stroke-width="1.25" stroke-dasharray="4 3"/>'
    )

    # Top memory hooks inside core: SharedSemBank & Multi-Anchor Value
    parts.append(f'<line x1="{cx}" y1="212" x2="{cx}" y2="202" stroke="{c["arrow"]}" stroke-width="1.25"/>')
    parts.append(
        f'<path d="M {cx} 202 L {cx - 74} 202 L {cx - 74} 197" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.2"/>'
    )
    parts.append(
        f'<path d="M {cx} 202 L {cx + 74} 202 L {cx + 74} 197" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.2"/>'
    )
    _arch_pill(parts, c, cx - 146, 174, 138, 24, "SharedSemBank", stroke=c["green"], fill=c["green_fill"], rx=8, fs=11.0)
    _arch_pill(parts, c, cx + 8, 174, 138, 24, "Value Anchors", stroke=c["stroke_mid"], fill=c["pill"], rx=8, fs=11.0)
    parts.append(
        f'<path d="M {cx - 74} 174 L {cx - 74} 169 L {cx} 169" fill="none" stroke="{c["arrow"]}" stroke-width="1.15"/>'
    )
    parts.append(
        f'<path d="M {cx + 74} 174 L {cx + 74} 169 L {cx} 169" fill="none" stroke="{c["arrow"]}" stroke-width="1.15"/>'
    )

    # Left-side calm dot leaders (aligned cleanly into open negative space)
    _arch_leader(
        parts,
        c,
        bx,
        186,
        bx - 38,
        180,
        "Memory & values",
        c["text"],
        sub="SemBank + value route",
        align="end",
        dot_color=c["green"],
    )
    _arch_leader(
        parts,
        c,
        bx,
        296,
        bx - 38,
        296,
        "Sparse MoE \u00b7 18L",
        c["amber"],
        sub="13.6M active / 25.4M wt",
        align="end",
    )
    _arch_leader(
        parts,
        c,
        bx,
        436,
        bx - 38,
        436,
        "Householder state",
        c["blue"],
        sub="S_t = \u03b1S + \u03b2(v\u2212Sk)k\u1d40",
        align="end",
    )

    # Embedding + SkipHashEngram + Entry L0-L2
    _arch_pill(
        parts,
        c,
        cx - 165,
        510,
        330,
        38,
        "Embedding + Engram + L0\u2013L2",
        stroke=c["stroke"],
        fill=c["pill"],
        rx=12,
        fs=13,
    )
    _arch_leader(
        parts,
        c,
        cx - 165,
        529,
        bx - 38,
        529,
        "3:1 Hybrid stack",
        c["text"],
        sub="9 DeltaNet + 3 Global GQA",
        align="end",
        dot_color=c["stroke"],
    )
    _arch_leader(
        parts,
        c,
        cx + 165,
        529,
        cx + 236,
        529,
        "12 CubeCL kernels",
        c["text"],
        sub="\u226415.38 KiB LDS \u00b7 0 atomics",
        align="start",
    )

    # Concrete tokens at bottom with BOS boundary highlighting state reset
    toks = [("def", 66), ("_kora", 80), ("<BOS>", 82), ("_next", 80)]
    gap = 10
    total_w = sum(w for _, w in toks) + gap * (len(toks) - 1)
    tx = cx - total_w / 2
    ty = 584
    for tok, tw in toks:
        if tok == "<BOS>":
            _arch_pill(parts, c, tx, ty, tw, 40, tok, stroke=c["blue"], fill=c["blue_fill"], rx=10, fs=14.5)
            _arch_leader(
                parts,
                c,
                tx + tw / 2,
                ty + 40,
                tx + tw / 2 + 76,
                ty + 66,
                "BOS resets S_t = 0",
                c["blue"],
                sub="0.00e0 cross-doc leak",
                align="start",
            )
        else:
            _arch_pill(parts, c, tx, ty, tw, 40, tok, stroke=c["stroke_mid"], txt_color=c["muted"], rx=10, fs=14.5)
        parts.append(
            f'<line x1="{tx + tw/2:.1f}" y1="{ty}" x2="{tx + tw/2:.1f}" y2="{ty - 34}" '
            f'stroke="{c["arrow"]}" stroke-width="1.3" marker-end="url(#arr)"/>'
        )
        tx += tw + gap

    _arch_legend(parts, c, H - 18, (
        ("stroke", "Trunk & norms"),
        ("blue", "DeltaNet attention & BOS reset"),
        ("amber", "Sparse Top-2 MoE & CopyDoc"),
        ("green", "2× loop, memory & KV savings"),
    ))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# 1b. Kora v5.0 Iso-Param Lean-A Architecture (Cartesia / _arch_core_svgs style)
# ---------------------------------------------------------------------------

V50_ARCH_DESC = (
    "Minimalist monograph schematic of the Kora v5.0 Iso-Param Lean-A architecture (3:1 channel-wise "
    "Kimi KDA DeltaNet plus two Shared Global KV banks, Zero-Centered RMSNorm, iso-parameter FFN "
    "reinvestment removing SharedSemBank and auxiliary trunk regularization, and a 2x recurrent core "
    "with opt-in Ouro adaptive early-exit expanding 12 stored layers to 18 effective layers at 25.49M "
    "weights). Bottom concrete tokens including a BOS boundary feed Embedding, SkipHashEngram and "
    "Entry blocks (L0-L2) into a stacked 2x recurrent core (L3-L8) combining CanonConv to 3:1 Kimi "
    "KDA (64-channel decay alpha_t, Householder beta in (0, 2), exact BOS state reset S_t = 0) with "
    "two Shared Global KV banks (L3 and L7 reused by L11), two-stream mHC2 residual rails, expanded "
    "Shared FFN and Top-2 Sparse MoE re-routed on Pass 2 via Loop Cue or Ouro Halt Head, and "
    "Multi-Anchor Value routes, exiting through L9-L11 into Linear plus DualCopyDoc and softmax "
    "while cutting live 4K FP32 KV cache by 82.5 percent to 8.41 MiB."
)


def build_v50_architecture(theme: str, rd=None) -> str:
    """Build minimalist Cartesia-style Kora v5.0 Iso-Param Lean-A schematic."""
    c = ARCH_THEMES[theme]
    W, H = 1040, 742
    parts = _arch_header(
        W,
        H,
        f"kora-v50-arch-title-{theme}",
        f"kora-v50-arch-desc-{theme}",
        "Kora v5.0 Iso-Param Lean-A architecture",
        V50_ARCH_DESC,
        c,
    )

    _arch_caption(parts, c, "Kora v5.0 Lean-A \u00b7 3:1 Kimi KDA + 2 Shared KV + Sparse MoE")
    cx = 488

    # Top Output Pill
    _arch_pill(parts, c, cx - 175, 36, 350, 42, "Linear + DualCopyDoc + softmax", rx=13, fs=14)
    _arch_leader(
        parts,
        c,
        cx - 175,
        57,
        cx - 218,
        48,
        "Pointer copy mix",
        c["amber"],
        sub="(1 \u2212 \u03bb) P_vocab + \u03bb P_copy",
        align="end",
    )
    _arch_leader(
        parts,
        c,
        cx + 175,
        57,
        cx + 236,
        48,
        "4K live KV cache",
        c["green"],
        sub="8.41 MiB (\u221282.5% vs v3.0)",
        align="start",
    )

    # Exit blocks (L9-L11) between Recurrent Core and Output
    _arch_pill(parts, c, cx - 145, 98, 290, 32, "Exit blocks \u00b7 L9\u2013L11", stroke=c["stroke_mid"], rx=10, fs=12.5)
    parts.append(
        f'<line x1="{cx}" y1="98" x2="{cx}" y2="84" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>'
    )
    _arch_leader(
        parts,
        c,
        cx + 145,
        114,
        cx + 236,
        114,
        "2 Shared Global KV",
        c["text"],
        sub="L3 & L7 banks reused by L11",
        align="start",
        dot_color=c["green"],
    )

    # Stacked Recurrent Core Frame (L3-L8, 2x loop)
    bx, by, bw, bh = cx - 195, 166, 390, 316
    _stacked_frame(parts, c, bx, by, bw, bh, "\u00d72 loop", rx=20, dx=10, dy=8)

    # Exit arrow from core top to Exit pill
    parts.append(
        f'<line x1="{cx}" y1="{by}" x2="{cx}" y2="136" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>'
    )

    # External Pass-2 feedback loop on the right of the stacked frame
    loop_x = bx + bw + 72
    cue_y, cue_h = by + 132, 30
    parts.append(
        f'<path d="M {bx + bw + 20:.1f} {by + 30:.1f} L {loop_x:.1f} {by + 30:.1f} '
        f'L {loop_x:.1f} {cue_y}" fill="none" stroke="{c["green"]}" stroke-width="1.45"/>'
    )
    parts.append(
        f'<path d="M {loop_x:.1f} {cue_y + cue_h} '
        f'L {loop_x:.1f} {by + bh - 28:.1f} L {bx + bw + 6:.1f} {by + bh - 28:.1f}" '
        f'fill="none" stroke="{c["green"]}" stroke-width="1.45" marker-end="url(#arr-green)"/>'
    )
    _arch_pill(
        parts,
        c,
        loop_x - 48,
        cue_y,
        96,
        cue_h,
        "+Cue / Ouro",
        stroke=c["green"],
        fill=c["green_fill"],
        txt_color=c["green"],
        rx=9,
        fs=11.5,
    )
    _arch_leader(
        parts,
        c,
        loop_x + 48,
        cue_y + cue_h / 2,
        loop_x + 74,
        cue_y + cue_h / 2,
        "2\u00d7 Loop \u00b7 Ouro",
        c["green"],
        sub="18 eff. L \u00b7 E[r] = 1.35",
        align="start",
    )

    # Entry arrow into core bottom
    parts.append(
        f'<line x1="{cx}" y1="510" x2="{cx}" y2="466" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>'
    )

    # Inside Recurrent Core (Bottom -> Top)
    _arch_pill(
        parts,
        c,
        cx - 148,
        412,
        296,
        48,
        "Canon -> 3:1 Kimi KDA",
        stroke=c["blue"],
        fill=c["blue_fill"],
        rx=11,
        fs=13,
        sub="64-ch \u03b1_t \u00b7 \u03b2 \u2208 (0,2) \u00b7 2 Shared KV",
    )
    parts.append(
        f'<line x1="{cx}" y1="412" x2="{cx}" y2="394" stroke="{c["arrow"]}" stroke-width="1.35" marker-end="url(#arr)"/>'
    )
    _arch_pill(parts, c, cx - 148, 356, 296, 32, "mHC2 mix & Zero-Centered Norm", stroke=c["stroke_mid"], rx=10, fs=12.0)

    # Two-stream residual skips around Attention
    rx1, rx2 = cx + 165, cx + 174
    parts.append(
        f'<path d="M {cx} 470 L {rx1} 470 L {rx1} 372 L {cx + 154} 372" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 476 L {rx2} 476 L {rx2} 366 L {cx + 154} 366" '
        f'fill="none" stroke="{c["stroke_mid"]}" stroke-width="1.25" stroke-dasharray="4 3"/>'
    )

    # Split into Parallel Iso-Param Shared FFN + Top-2 Sparse MoE
    parts.append(f'<line x1="{cx}" y1="356" x2="{cx}" y2="338" stroke="{c["arrow"]}" stroke-width="1.3"/>')
    parts.append(
        f'<path d="M {cx} 338 L {cx - 76} 338 L {cx - 76} 326" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 338 L {cx + 76} 338 L {cx + 76} 326" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.25" marker-end="url(#arr-amber)"/>'
    )
    _arch_pill(parts, c, cx - 148, 272, 140, 48, "Iso-Param FFN", rx=11, fs=12.5, sub="Expanded ReLU\u00b2")
    _arch_pill(
        parts,
        c,
        cx + 8,
        272,
        140,
        48,
        "Top-2 Sparse MoE",
        stroke=c["amber"],
        fill=c["amber_fill"],
        rx=11,
        fs=12.5,
        sub="2 of 12 \u00b7 ReLU\u00b2",
    )

    # Merge into upper mHC2 mix & Zero-Centered Norm
    parts.append(
        f'<path d="M {cx - 76} 272 L {cx - 76} 258 L {cx} 258 L {cx} 248" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx + 76} 272 L {cx + 76} 258 L {cx} 258" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.25"/>'
    )
    _arch_pill(parts, c, cx - 148, 212, 296, 32, "mHC2 mix & Zero-Centered Norm", stroke=c["stroke_mid"], rx=10, fs=12.0)
    parts.append(
        f'<path d="M {cx} 345 L {rx1} 345 L {rx1} 228 L {cx + 154} 228" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 350 L {rx2} 350 L {rx2} 222 L {cx + 154} 222" '
        f'fill="none" stroke="{c["stroke_mid"]}" stroke-width="1.25" stroke-dasharray="4 3"/>'
    )

    # Lean top hook inside core: Multi-Anchor Value Routes only (SharedSemBank removed & reinvested)
    parts.append(f'<line x1="{cx}" y1="212" x2="{cx}" y2="198" stroke="{c["arrow"]}" stroke-width="1.25"/>')
    _arch_pill(
        parts,
        c,
        cx - 124,
        174,
        248,
        24,
        "Multi-Anchor Value Routes (Lean)",
        stroke=c["green"],
        fill=c["green_fill"],
        rx=8,
        fs=11.0,
    )
    parts.append(f'<line x1="{cx}" y1="174" x2="{cx}" y2="166" stroke="{c["arrow"]}" stroke-width="1.15"/>')

    # Left-side calm dot leaders
    _arch_leader(
        parts,
        c,
        bx,
        186,
        bx - 38,
        180,
        "Lean reinvestment",
        c["text"],
        sub="No SemBank \u00b7 +FFN width",
        align="end",
        dot_color=c["green"],
    )
    _arch_leader(
        parts,
        c,
        bx,
        296,
        bx - 38,
        296,
        "Sparse MoE \u00b7 18L",
        c["amber"],
        sub="13.69M active / 25.49M wt",
        align="end",
    )
    _arch_leader(
        parts,
        c,
        bx,
        436,
        bx - 38,
        436,
        "Channel-wise KDA",
        c["blue"],
        sub="S_t = Diag(\u03b1_t)S + \u03b2(v\u2212Sk)k\u1d40",
        align="end",
    )

    # Embedding + SkipHashEngram + Entry L0-L2
    _arch_pill(
        parts,
        c,
        cx - 165,
        510,
        330,
        38,
        "Embedding + Engram + L0\u2013L2",
        stroke=c["stroke"],
        fill=c["pill"],
        rx=12,
        fs=13,
    )
    _arch_leader(
        parts,
        c,
        cx - 165,
        529,
        bx - 38,
        529,
        "3:1 Hybrid stack",
        c["text"],
        sub="9 Kimi KDA + 2 Shared GQA",
        align="end",
        dot_color=c["stroke"],
    )
    _arch_leader(
        parts,
        c,
        cx + 165,
        529,
        cx + 236,
        529,
        "16 CubeCL kernels",
        c["text"],
        sub="\u226414.72 KiB LDS \u00b7 0 atomics",
        align="start",
    )

    # Concrete tokens at bottom with BOS boundary highlighting state reset
    toks = [("def", 66), ("_kora", 80), ("<BOS>", 82), ("_next", 80)]
    gap = 10
    total_w = sum(w for _, w in toks) + gap * (len(toks) - 1)
    tx = cx - total_w / 2
    ty = 584
    for tok, tw in toks:
        if tok == "<BOS>":
            _arch_pill(parts, c, tx, ty, tw, 40, tok, stroke=c["blue"], fill=c["blue_fill"], rx=10, fs=14.5)
            _arch_leader(
                parts,
                c,
                tx + tw / 2,
                ty + 40,
                tx + tw / 2 + 76,
                ty + 66,
                "BOS resets S_t = 0",
                c["blue"],
                sub="0.00e0 cross-doc leak",
                align="start",
            )
        else:
            _arch_pill(parts, c, tx, ty, tw, 40, tok, stroke=c["stroke_mid"], txt_color=c["muted"], rx=10, fs=14.5)
        parts.append(
            f'<line x1="{tx + tw/2:.1f}" y1="{ty}" x2="{tx + tw/2:.1f}" y2="{ty - 34}" '
            f'stroke="{c["arrow"]}" stroke-width="1.3" marker-end="url(#arr)"/>'
        )
        tx += tw + gap

    _arch_legend(parts, c, H - 18, (
        ("stroke", "Trunk & zero-centered norms"),
        ("blue", "Kimi KDA, Shared KV & BOS reset"),
        ("amber", "Sparse Top-2 MoE & CopyDoc"),
        ("green", "2\u00d7 loop, Ouro & \u221282.5% KV"),
    ))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# 2. Kora v4.0 Hybrid-Loop & Pure-Rust Burn / CubeCL Benchmarks
#    (exact _charts_readme_minimal_svgs / kora_v30_benchmarks grid & style)
# ---------------------------------------------------------------------------


def build_v40_burn_benchmarks(theme: str, rd=None) -> str:
    """Build minimalist monograph 4-panel chart matching kora_v30_benchmarks exactly."""
    rd = _get_rd(rd)
    W, H = 1040, 826
    title = "Kora v4.0 \u2192 v5.0 & Pure-Rust GPU Benchmarks"
    desc = (
        "Minimalist monograph four-panel benchmark chart for Kora v4.0 through v5.0 Iso-Param Lean-A "
        "across pure-Rust Burn/CubeCL Vulkan and native ROCm/HIP (kora-rs-hip) on RX 7900 XTX. Shows "
        "two-seed 1 GiB unique replication across seeds 4829 and 9059 (1.2572 vs 1.2595 v4.0 and "
        "1.2637 v3.0 Mix BPB, -0.00656 delta, -0.01519 OOD Wikipedia, 82.5 percent smaller 4K KV "
        "cache via 3:1 Kimi KDA plus two Shared Global KV banks), the 6.72x Vulkan optimization ladder, "
        "and 1.80x to 2.02x native Rust ROCm/HIP speedups (80.6K Arena 25M, 44.2K Kora-150M 4K, "
        "18.2K Flagship 510M 4K), 500M Kora-150M Ouro reaching 0.8314 Mix and 0.6183 Code BPB, "
        "and H100 and B200 Pass 5c."
    )

    s = _ChartSvg("v4bench", W, H, theme, rd, title, desc)
    c = s.c
    green, blue, amber, neutral = c["green"], c["blue"], c["amber"], c["series"]["T0"]

    # Header directly on seamless canvas (no loud colored pill)
    s.text(28, 42, title, 21.5, c["ink"], weight=700)
    s.text(
        28,
        64,
        "25.49M / 13.69M arena (2-seed 1 GiB) \u00b7 Pure-Rust Vulkan (Burn) & Native ROCm/HIP (kora-rs-hip) on RX 7900 XTX",
        12.5,
        c["ink2"],
    )

    s.legend_strip(28, 86, (
        (neutral, "Baseline (v3.0 / initial)"),
        (blue, "v4.0 milestone / domain gain"),
        (green, "Kora v5.0 Lean-A & native HIP"),
        (amber, "Cloud H100 reference"),
    ))

    # Top 4-column unified hairline KPI strip
    s.kpi_strip(
        28,
        102,
        984,
        98,
        [
            {
                "value": "1.2572 BPB",
                "label": "v5.0 Lean-A \u00b7 2-seed",
                "subs": (f"{MINUS}0.00656 vs v3.0 ({MINUS}0.0024 v4.0)", f"{MINUS}17.3% vs Dense (1.5195)"),
                "accent": green,
            },
            {
                "value": f"{MINUS}0.0152 BPB",
                "label": "OOD Wikipedia (2-seed)",
                "subs": ("1.6304 vs 1.6456 BPB", f"8.41 MiB 4K KV ({MINUS}82.5%)"),
                "accent": green,
            },
            {
                "value": "80.6K tok/s",
                "label": "Arena 25M v5.0 HIP",
                "subs": ("1.80\u00d7 vs Vulkan (44.8K)", "97.6K synthetic Vulkan peak"),
                "accent": green,
            },
            {
                "value": "44.2K tok/s",
                "label": "Kora-150M 4K HIP",
                "subs": ("2.02\u00d7 vs Vulkan (21.9K) \u00b7 45.1K peak", "510M 4K HIP: 18.2K (16.5K ckpt)"),
                "accent": green,
                "val_size": 20.0,
            },
        ],
    )

    # ======================================================================
    # Panel A (Top-Left): Two-Seed 1 GiB Replication (exact kora_v30_benchmarks style)
    # ======================================================================
    pa_x, pa_y, pa_w, pa_h = 28, 216, 484, 286
    s.card(pa_x, pa_y, pa_w, pa_h)
    s.card_header(pa_x, pa_y, pa_w, "Two-Seed 1 GiB Replication", "Lower BPB is better")

    s.text(pa_x + 18, pa_y + 60, "Model", 11.0, c["ink3"], weight=600, mono=True)
    s.rect(pa_x + 168, pa_y + 52, 13, 7, c["panel"], stroke=neutral, sw=1.2, rx=2.5)
    s.text(pa_x + 187, pa_y + 60, "seed 4829", 11.0, c["ink2"], mono=True)
    s.rect(pa_x + 270, pa_y + 52, 13, 7, neutral, rx=2.5)
    s.text(pa_x + 289, pa_y + 60, "seed 9059", 11.0, c["ink2"], mono=True)
    s.text(pa_x + pa_w - 18, pa_y + 60, "Mix BPB", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    bx0, bx1 = pa_x + 178, pa_x + pa_w - 84
    sx_a = _lin(1.2545, 1.2655, bx0, bx1)
    ga_top, ga_bot = pa_y + 72, pa_y + 219
    for gv in (1.256, 1.259, 1.262, 1.265):
        gx = sx_a(gv)
        s.line(gx, ga_top, gx, ga_bot, c["hair"], sw=1.0)
        s.text(gx, ga_bot + 16, f"{gv:.3f}", 11.0, c["ink3"], anchor="middle", mono=True)
    s.line(bx0, ga_bot, bx1, ga_bot, c["axis"], sw=1.1)

    rep_rows = (
        ("Kora v3.0 Control", "12L \u00b7 48.0 MiB KV", 1.26390, 1.26352, c["panel"], neutral, neutral, c["ink"], c["ink3"], False),
        ("v4.0 Hybrid-Loop 18L", f"{MINUS}57.5% KV \u00b7 20.4 MiB", 1.25968, 1.25937, c["blue_fill"], blue, blue, c["ink"], blue, False),
        ("v5.0 Iso-Lean-A 18L", f"{MINUS}82.5% KV \u00b7 44.8K tok/s", 1.25642, 1.25789, c["panel"], green, green, green, green, True),
    )
    for i, (mname, msub, v48, v90, f_48, st_48, f_90, col_t, col_s, is_champ) in enumerate(rep_rows):
        ymid = pa_y + 92 + i * 48
        if is_champ:
            s.rect(pa_x + 10, ymid - 21, pa_w - 20, 44, c["green_fill"], stroke=green, sw=1.0, rx=8.0, stroke_opacity=0.55)
        s.text(pa_x + 18, ymid - 3, mname, 12.0, col_t, weight=700 if is_champ else 600)
        s.text(pa_x + 18, ymid + 14, msub, 11.0, col_s, weight=600 if is_champ else 400, tabular=True)
        w48 = max(8.0, sx_a(v48) - bx0)
        w90 = max(8.0, sx_a(v90) - bx0)
        s.rect(bx0, ymid - 11, w48, 8, f_48, stroke=st_48, sw=1.2, rx=4.0)
        s.rect(bx0, ymid + 3, w90, 8, f_90, rx=4.0)
        s.text(pa_x + pa_w - 18, ymid - 3, f"{v48:.4f}", 11.5, c["ink"] if is_champ else c["ink2"], weight=600 if is_champ else 400, anchor="end", mono=True)
        s.text(pa_x + pa_w - 18, ymid + 14, f"{v90:.4f}", 11.5, green if is_champ else c["ink"], weight=700 if is_champ else 500, anchor="end", mono=True)

    s.line(pa_x + 16, pa_y + 244, pa_x + pa_w - 16, pa_y + 244, c["hair"], sw=1.0)
    s.text(
        pa_x + pa_w / 2,
        pa_y + 269,
        f"v4.5 Full (KDA+SemBank): 1.2578 \u00b7 Dense: 1.5195",
        11.0,
        c["ink2"],
        weight=600,
        anchor="middle",
        mono=True,
    )

    # ======================================================================
    # Panel B (Top-Right): Two-Seed Domain Gains (exact kora_v30_benchmarks Panel C)
    # ======================================================================
    pb_x, pb_y, pb_w, pb_h = 528, 216, 484, 286
    s.card(pb_x, pb_y, pb_w, pb_h)
    s.card_header(pb_x, pb_y, pb_w, "Two-Seed Domain Gains", "v5.0 vs v3.0 \u00b7 10/10 wins", meta_fill=green)

    s.text(pb_x + 18, pb_y + 60, "Domain", 11.0, c["ink3"], weight=600, mono=True)
    s.legend_strip(pb_x + 82, pb_y + 60, ((green, "OOD Wiki & Mix"), (blue, "Other domains")))
    s.text(pb_x + pb_w - 18, pb_y + 60, "\u0394BPB (2-seed mean)", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    cx0, cx1 = pb_x + 158, pb_x + pb_w - 118
    sx_b = _lin(-0.0160, 0.0, cx0, cx1)
    gb_top, gb_bot = pb_y + 70, pb_y + 224
    for gv in (-0.015, -0.008, 0.0):
        gx = sx_b(gv)
        s.line(gx, gb_top, gx, gb_bot, c["axis"] if gv == 0.0 else c["hair"], sw=1.25 if gv == 0.0 else 1.0)
        glab = "0" if gv == 0.0 else f"{MINUS}{abs(gv):.3f}"
        s.text(gx, gb_bot + 16, glab, 11.0, c["ink2"] if gv == 0.0 else c["ink3"], weight=600 if gv == 0.0 else 400, anchor="middle", mono=True)
    s.line(cx0, gb_bot, cx1, gb_bot, c["axis"], sw=1.0)
    s.text(pb_x + 18, gb_bot + 16, "\u2190 better (lower)", 11.0, green, weight=600, mono=True)

    dom_rows = (
        ("OOD Wiki (2-seed)", -0.01519, green, True),
        ("Code", -0.00735, blue, False),
        ("Mix (45/30/25)", -0.00656, green, True),
        ("English Web", -0.00648, blue, False),
        ("Cosmopedia", -0.00601, blue, False),
        ("vs v4.0 Mix", -0.00237, blue, False),
    )
    for i, (dlbl, dval, col, emph) in enumerate(dom_rows):
        ymid = pb_y + 84 + i * 25
        if dlbl.startswith("Mix"):
            s.rect(pb_x + 10, ymid - 11, pb_w - 20, 22, c["green_fill"], stroke=green, sw=1.0, rx=6.0, stroke_opacity=0.5)
        s.text(pb_x + 18, ymid + 4, dlbl, 11.5, green if emph else c["ink"], weight=700 if emph else 500)
        x_end = sx_b(dval)
        s.rect(x_end, ymid - 4.5, max(6.0, cx1 - x_end), 9, col, rx=4.0)
        s.text(pb_x + pb_w - 18, ymid + 4, f"{MINUS}{abs(dval):.5f} BPB", 11.0, col, weight=700 if emph else 600, anchor="end", mono=True)

    s.line(pb_x + 16, pb_y + 248, pb_x + pb_w - 16, pb_y + 248, c["hair"], sw=1.0)
    s.text(
        pb_x + pb_w / 2,
        pb_y + 271,
        f"4K live KV: 8.41 vs 48.00 MiB ({MINUS}82.5%) \u00b7 lean trunk",
        11.0,
        green,
        weight=600,
        anchor="middle",
        mono=True,
    )

    # ======================================================================
    # Panel C (Bottom-Left): Pure-Rust Vulkan Optimization Ladder
    # ======================================================================
    pc_x, pc_y, pc_w, pc_h = 28, 518, 484, 268
    s.card(pc_x, pc_y, pc_w, pc_h)
    s.card_header(pc_x, pc_y, pc_w, "Arena 25M Vulkan Optimization Ladder", "RX 7900 XTX \u00b7 F16")

    s.text(pc_x + 18, pc_y + 60, "Milestone", 11.0, c["ink3"], weight=600, mono=True)
    s.text(pc_x + pc_w - 18, pc_y + 60, "Peak tok/s (gain)", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    opt_rows = (
        ("Initial Burn Vulkan", 14.52, "1.00\u00d7", neutral, False),
        ("Tight MoE + F16", 33.34, "2.30\u00d7", blue, False),
        ("10 CubeCL Kernels", 72.37, "4.98\u00d7", blue, False),
        ("Wave64 CMMA Flash", 84.41, "5.81\u00d7", blue, False),
        ("F16 Polar + Direct CE", 92.75, "6.39\u00d7", blue, False),
        ("Packed mHC2 + Turbo", 97.61, "6.72\u00d7", green, True),
    )
    obx, obw = pc_x + 178, 166
    for i, (olbl, ktok, mult, col, is_top) in enumerate(opt_rows):
        ym = pc_y + 82 + i * 23
        if is_top:
            s.rect(pc_x + 10, ym - 10.5, pc_w - 20, 21, c["green_fill"], stroke=green, sw=0.9, rx=5.0, stroke_opacity=0.5)
        s.text(pc_x + 18, ym + 4, olbl, 11.2, green if is_top else c["ink2"], weight=700 if is_top else 400)
        s.rect(obx, ym - 4, obw, 8, c["hair"], rx=4.0)
        s.rect(obx, ym - 4, max(6.0, obw * (ktok / 100.0)), 8, col, rx=4.0)
        s.text(pc_x + pc_w - 18, ym + 4, f"{ktok:.1f}K ({mult})", 11.0, green if is_top else c["ink2"], weight=700 if is_top else 400, anchor="end", mono=True)

    s.line(pc_x + 16, pc_y + 216, pc_x + pc_w - 16, pc_y + 216, c["hair"], sw=1.0)
    s.text(
        pc_x + 18,
        pc_y + 237,
        "Real 1 GiB V_Stack: 71.4\u201376.7K Vulkan vs 49.8K ROCm (+43%)",
        11.2,
        green,
        weight=600,
    )
    s.text(
        pc_x + 18,
        pc_y + 255,
        "16/16 fused SPIR-V kernels \u00b7 0 PyTorch \u00b7 0 ROCm \u00b7 0 overflows",
        11.0,
        c["ink3"],
        mono=True,
    )

    # ======================================================================
    # Panel D (Bottom-Right): v5.0 Local HIP vs Vulkan & Cloud Scaling
    # ======================================================================
    pd_x, pd_y, pd_w, pd_h = 528, 518, 484, 268
    s.card(pd_x, pd_y, pd_w, pd_h)
    s.card_header(pd_x, pd_y, pd_w, "v5.0 Local Scaling & Cloud", "RX 7900 XTX & B200")

    # Upper sub-block: Local RX 7900 XTX Native Rust HIP vs Vulkan
    s.text(pd_x + 18, pd_y + 62, "RX 7900 XTX \u00b7 Pure-Rust HIP vs Vulkan", 12.0, c["ink"], weight=600)
    s.pill(pd_x + pd_w - 16, pd_y + 58, "2.02\u00d7 vs Vulkan", c["green_fill"], green, size=11.0)

    fbx, fbw = pd_x + 150, 142
    loc_rows = (
        ("Arena 25M (1K)", 80.6, "80.6K HIP \u00b7 44.8K Vk", green, True),
        ("Kora-150M (4K)", 44.2, "44.2K HIP \u00b7 21.9K Vk", green, False),
        ("Flagship 510M (4K)", 18.2, "18.2K HIP \u00b7 9.1K Vk", blue, False),
    )
    for i, (flbl, ftok, ftxt, col, is_top) in enumerate(loc_rows):
        ym = pd_y + 86 + i * 22
        if is_top:
            s.rect(pd_x + 10, ym - 10, pd_w - 20, 20, c["green_fill"], stroke=green, sw=0.9, rx=5.0, stroke_opacity=0.5)
        s.text(pd_x + 18, ym + 4, flbl, 11.0, green if is_top else c["ink2"], weight=700 if is_top else 400)
        s.rect(fbx, ym - 4, fbw, 8, c["hair"], rx=4.0)
        s.rect(fbx, ym - 4, max(6.0, fbw * (ftok / 85.0)), 8, col, rx=4.0)
        s.text(pd_x + pd_w - 18, ym + 4, ftxt, 11.0, green if is_top else c["ink2"], weight=700 if is_top else 400, anchor="end", mono=True)

    # Hairline divider
    s.line(pd_x + 16, pd_y + 150, pd_x + pd_w - 16, pd_y + 150, c["hair"], sw=1.0)

    # Lower sub-block: Cloud Hopper & Blackwell
    s.text(pd_x + 18, pd_y + 173, "Cloud 510M-A160M (Pass 5c WSD)", 12.0, c["ink"], weight=600)
    s.pill(pd_x + pd_w - 16, pd_y + 169, "6.55\u00d7 B200", c["green_fill"], green, size=11.0)

    cld_rows = (
        ("NVIDIA H100 80GB", 190.5, "190.5K \u00b7 56.8 GiB", amber, False),
        ("NVIDIA B200 180GB", 326.8, "326.8K \u00b7 108.0 GiB", green, True),
    )
    for i, (clbl, ctok, ctxt, col, is_top) in enumerate(cld_rows):
        ym = pd_y + 198 + i * 24
        s.text(pd_x + 18, ym + 4, clbl, 11.5, green if is_top else c["ink2"], weight=700 if is_top else 500)
        s.rect(fbx, ym - 4.5, fbw, 9, c["hair"], rx=4.0)
        s.rect(fbx, ym - 4.5, max(8.0, fbw * (ctok / 340.0)), 9, col, rx=4.0)
        s.text(pd_x + pd_w - 18, ym + 4, ctxt, 11.0, green if is_top else c["ink2"], weight=700 if is_top else 500, anchor="end", mono=True)

    s.text(
        pd_x + 18,
        pd_y + 255,
        "150M 500M: 0.8314 Mix \u00b7 0.6183 Code \u00b7 1.1484 Wiki",
        11.0,
        c["ink3"],
        mono=True,
    )

    # Seamless canvas footer
    s.text(
        28,
        H - 18,
        "Verified: 385/385 Burn + 144/144 HIP CPU tests \u00b7 5/5 Stages live \u00b7 0 atomics \u00b7 SHA-256 bit-exact --resume",
        11.0,
        c["ink3"],
    )
    return s.render()


# ---------------------------------------------------------------------------
# 3. 1 GiB Unique Chinchilla Tournament & Flagship 510M Cloud Qualification
#    (exact _charts_readme_minimal_svgs / kora_v30_benchmarks grid & style)
# ---------------------------------------------------------------------------


def build_chinchilla_1gib_tournament(theme: str, rd=None) -> str:
    """Build minimalist monograph 4-panel chart matching kora_v30_benchmarks & kora_vs_transformer."""
    rd = _get_rd(rd)
    W, H = 1040, 826
    title = "1 GiB Chinchilla Tournament & 510M Cloud Qualification"
    desc = (
        "Minimalist monograph four-panel figure summarizing Kora's 1 GiB unique Chinchilla-saturated "
        "tournament (263.4M unique tokens, 19.32 tokens per active parameter, NVIDIA B200) and Flagship "
        "510M-A160M Pass 5c live H100 and B200 hardware qualification. Shows Full GrandStack reaching "
        "0.94445 Mix BPB (-0.00286, p = 1.000, leading 12 of 12 checkpoints), Zero-Cost plus Bilinear "
        "Copy winning 11 of 11 metrics at zero extra cost (0.94568 Mix BPB, 75.8 percent OOD Wiki doc "
        "wins, +1.73 pp ARC-Easy), 510M-A160M Pass 5c reaching 326.8K WSD tok/s on B200 (6.55x) and "
        "190.5K WSD tok/s on H100 (3.82x), and live H100 Stage 2 through Stage 4 Dr.GRPO RLVR and "
        "libseccomp2 verification with 0 of 7,824 MoE route flips."
    )

    s = _ChartSvg("chinchilla", W, H, theme, rd, title, desc)
    c = s.c
    green, blue, amber, red, neutral = c["green"], c["blue"], c["amber"], c["red"], c["series"]["T0"]

    # Header directly on seamless canvas
    s.text(28, 42, title, 21.5, c["ink"], weight=700)
    s.text(
        28,
        64,
        "263.4M unique tokens (19.32 tok/active) \u00b7 NVIDIA B200 & H100 \u00b7 25.43M/A13.63M arena & 510M-A160M flagship",
        12.5,
        c["ink2"],
    )

    s.legend_strip(28, 86, (
        (neutral, "v2.7 baseline"),
        (blue, "Zero-Cost + Bilinear / 2K–4K"),
        (green, "Best (GrandStack / 1K / verified)"),
        (amber, "H100 / sandbox"),
        (red, "Regression (rejected)"),
    ))

    # Top 4-column unified hairline KPI strip
    s.kpi_strip(
        28,
        102,
        984,
        98,
        [
            {
                "value": "0.94445 BPB",
                "label": "Full GrandStack \u00b7 B200",
                "subs": (f"{MINUS}0.00286 vs Base (p = 1.000)", "Leads all 12/12 checkpoints"),
                "accent": green,
            },
            {
                "value": "11 / 11 Wins",
                "label": "Zero-Cost + Bilinear Copy",
                "subs": (f"0.94568 ({MINUS}0.00163 \u00b7 0 cost)", "75.8% OOD Wiki doc wins"),
                "accent": blue,
            },
            {
                "value": "326.8K tok/s",
                "label": "510M B200 Pass 5c WSD",
                "subs": ("6.55\u00d7 speedup \u00b7 accum = 1", f"108.0 GiB VRAM ({MINUS}34.0 GiB)"),
                "accent": green,
            },
            {
                "value": "190.5K tok/s",
                "label": "510M H100 Pass 5c WSD",
                "subs": ("3.82\u00d7 speedup \u00b7 56.8 GiB", "Stage 4 RLVR: 0 / 7,824 flips"),
                "accent": amber,
                "val_size": 20.0,
            },
        ],
    )

    # ======================================================================
    # Panel A (Top-Left): 1 GiB Tournament Lollipop Axis (exact kora_vs_transformer style)
    # ======================================================================
    pa_x, pa_y, pa_w, pa_h = 28, 216, 484, 286
    s.card(pa_x, pa_y, pa_w, pa_h)
    s.card_header(pa_x, pa_y, pa_w, "1 GiB Unique Tournament (263.4M tok)", "lower is better")

    s.text(pa_x + 18, pa_y + 60, "Arm (seed 4829)", 11.0, c["ink3"], weight=600, mono=True)
    s.text(pa_x + pa_w - 86, pa_y + 60, "Mix BPB", 11.0, c["ink3"], weight=600, anchor="end", mono=True)
    s.text(pa_x + pa_w - 18, pa_y + 60, "\u0394 Base", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    gx0, gx1 = pa_x + 178, pa_x + 332
    sx_a = _lin(0.9438, 0.9486, gx0, gx1)
    ga_top, ga_bot = pa_y + 70, pa_y + 216
    for gv in (0.944, 0.946, 0.948):
        gx = sx_a(gv)
        s.line(gx, ga_top, gx, ga_bot, c["hair"], sw=1.0)
        s.text(gx, ga_bot + 16, f"{gv:.3f}", 11.0, c["ink3"], anchor="middle", mono=True)
    x_ref = sx_a(0.94731)

    # Highlight champion row first so vertical ref axis stays crisp on top
    s.rect(pa_x + 10, pa_y + 76, pa_w - 20, 30, c["green_fill"], stroke=green, sw=1.0, rx=6.0, stroke_opacity=0.55)
    s.line(x_ref, ga_top, x_ref, ga_bot, c["axis"], sw=1.25)

    arm_rows = (
        ("Full GrandStack (raw)", 0.94445, f"{MINUS}0.00286", green, True, c["green_fill"]),
        ("Zero-Cost + Bilinear", 0.94568, f"{MINUS}0.00163", blue, True, c["panel"]),
        ("Kora v2.7 Baseline", 0.94731, "base", neutral, False, c["panel"]),
        ("With Pointer HeadMuon", 0.94783, "+0.00052", red, False, c["panel"]),
    )
    for i, (albl, bpb, dtxt, col, is_win, surf) in enumerate(arm_rows):
        ym = pa_y + 91 + i * 35
        s.text(pa_x + 18, ym + 4, albl, 11.5, col if i in (0, 3) else c["ink"], weight=700 if is_win else 400)
        if dtxt != "base":
            s.line(sx_a(bpb), ym, x_ref, ym, col, sw=1.9 if i == 0 else 1.6)
        s.ringed_dot(sx_a(bpb), ym, col, surf, r=4.4 if i == 0 else 4.0)
        s.text(pa_x + pa_w - 86, ym + 4, f"{bpb:.5f}", 11.0, col if i == 0 else c["ink2"], weight=700 if i == 0 else 400, anchor="end", mono=True)
        s.text(pa_x + pa_w - 18, ym + 4, dtxt, 11.0, col if dtxt != "base" else c["ink3"], weight=700 if is_win else 500, anchor="end", mono=True)

    s.line(pa_x + 16, pa_y + 244, pa_x + pa_w - 16, pa_y + 244, c["hair"], sw=1.0)
    s.text(
        pa_x + 18,
        pa_y + 269,
        "LoopCore 2\u00d7 (\u221233% stored): 0.96246 (+0.01515, capacity-bound)",
        11.0,
        c["ink3"],
        mono=True,
    )

    # ======================================================================
    # Panel B (Top-Right): 11/11 Sweep Diverging Left (exact kora_v30_benchmarks Panel C)
    # ======================================================================
    pb_x, pb_y, pb_w, pb_h = 528, 216, 484, 286
    s.card(pb_x, pb_y, pb_w, pb_h)
    s.card_header(pb_x, pb_y, pb_w, "11/11 Sweep: Zero-Cost + Bilinear", "\u0394 = 0 params \u00b7 p = 1.000", meta_fill=blue)

    s.text(pb_x + 18, pb_y + 60, "Metric (bar = \u0394%)", 11.0, c["ink3"], weight=600, mono=True)
    s.text(pb_x + pb_w - 18, pb_y + 60, "\u0394BPB vs Base", 11.0, blue, weight=600, anchor="end", mono=True)

    cx0, cx1 = pb_x + 162, pb_x + pb_w - 118
    sx_b = _lin(-2.0, 0.0, cx0, cx1)
    gb_top, gb_bot = pb_y + 70, pb_y + 224
    for gv in (-2.0, -1.0, 0.0):
        gx = sx_b(gv)
        s.line(gx, gb_top, gx, gb_bot, c["axis"] if gv == 0.0 else c["hair"], sw=1.25 if gv == 0.0 else 1.0)
        glab = "0%" if gv == 0.0 else f"{MINUS}{abs(gv):.0f}%"
        s.text(gx, gb_bot + 16, glab, 11.0, c["ink2"] if gv == 0.0 else c["ink3"], weight=600 if gv == 0.0 else 400, anchor="middle", mono=True)
    s.line(cx0, gb_bot, cx1, gb_bot, c["axis"], sw=1.0)
    s.text(pb_x + 18, gb_bot + 16, "\u2190 better (lower)", 11.0, blue, weight=600, mono=True)

    sweep_rows = (
        ("HumanEval BPB", -1.89, -0.01486, True),
        ("Cosmopedia", -0.40, -0.00324, False),
        ("Repeat-Rare", -0.33, -0.00217, False),
        ("Code", -0.26, -0.00174, False),
        ("OOD Wiki (75.8%)", -0.24, -0.00334, True),
        ("Mix (45/30/25)", -0.17, -0.00163, True),
    )
    for i, (slbl, rel_pct, dval, emph) in enumerate(sweep_rows):
        ymid = pb_y + 84 + i * 25
        if slbl.startswith("Mix"):
            s.rect(pb_x + 10, ymid - 11, pb_w - 20, 22, c["blue_fill"], stroke=blue, sw=1.0, rx=6.0, stroke_opacity=0.5)
        s.text(pb_x + 18, ymid + 4, slbl, 11.5, blue if emph else c["ink"], weight=700 if emph else 500)
        x_end = sx_b(rel_pct)
        s.rect(x_end, ymid - 4.5, max(8.0, cx1 - x_end), 9, blue, rx=4.0)
        s.text(pb_x + pb_w - 18, ymid + 4, f"{MINUS}{abs(dval):.5f} BPB", 11.0, blue, weight=700 if emph else 600, anchor="end", mono=True)

    s.line(pb_x + 16, pb_y + 248, pb_x + pb_w - 16, pb_y + 248, c["hair"], sw=1.0)
    s.text(
        pb_x + pb_w / 2,
        pb_y + 271,
        "ARC +1.73 pp (37.58%) \u00b7 LAMBADA 17.64% \u00b7 SemBank 63.9/64",
        11.0,
        blue,
        weight=600,
        anchor="middle",
        mono=True,
    )

    # ======================================================================
    # Panel C (Bottom-Left): Flagship 510M Pass 5c Cloud Speed (no nested boxes)
    # ======================================================================
    pc_x, pc_y, pc_w, pc_h = 28, 518, 484, 268
    s.card(pc_x, pc_y, pc_w, pc_h)
    s.card_header(pc_x, pc_y, pc_w, "Flagship 510M-A160M Pass 5c Speed", "131,072 tok/step \u00b7 Graphs")

    # Upper sub-block: NVIDIA B200
    s.text(pc_x + 18, pc_y + 62, "NVIDIA B200 180GB (accum = 1 \u00b7 108.0 GiB)", 12.0, c["ink"], weight=600)
    s.pill(pc_x + pc_w - 16, pc_y + 58, "326.8K WSD \u00b7 6.55\u00d7", c["green_fill"], green, size=11.0)

    cbx, cbw = pc_x + 150, 210
    for i, (clbl, ctok, col) in enumerate((
        ("1K context (phase 1)", 346.2, green),
        ("2K context (phase 2)", 312.5, blue),
        ("4K context (phase 3)", 299.7, blue),
    )):
        ym = pc_y + 85 + i * 21
        s.text(pc_x + 18, ym + 4, clbl, 11.0, c["ink2"])
        s.rect(cbx, ym - 4, cbw, 8, c["hair"], rx=4.0)
        s.rect(cbx, ym - 4, cbw * (ctok / 360.0), 8, col, rx=4.0)
        s.text(pc_x + pc_w - 18, ym + 4, f"{ctok:.1f}K tok/s", 11.0, col, weight=700 if i == 0 else 600, anchor="end", mono=True)

    s.line(pc_x + 16, pc_y + 148, pc_x + pc_w - 16, pc_y + 148, c["hair"], sw=1.0)

    # Lower sub-block: NVIDIA H100 & Baseline
    s.text(pc_x + 18, pc_y + 171, "NVIDIA H100 80GB (56.8 GiB) & Baseline", 12.0, c["ink"], weight=600)
    s.pill(pc_x + pc_w - 16, pc_y + 167, "190.5K WSD \u00b7 3.82\u00d7", c["amber_fill"], amber, size=11.0)

    for i, (clbl, ctok, ctxt, col, bold) in enumerate((
        ("H100 1K / 2K / 4K", 190.5, "199/185/179K", amber, True),
        ("Initial baseline", 49.9, "49.9K (1.00\u00d7)", neutral, False),
    )):
        ym = pc_y + 196 + i * 23
        s.text(pc_x + 18, ym + 4, clbl, 11.2, c["ink"] if bold else c["ink2"], weight=600 if bold else 400)
        s.rect(cbx, ym - 4, cbw, 8, c["hair"], rx=4.0)
        s.rect(cbx, ym - 4, max(8.0, cbw * (ctok / 360.0)), 8, col, rx=4.0)
        s.text(pc_x + pc_w - 18, ym + 4, ctxt, 11.0, col if bold else c["ink2"], weight=700 if bold else 400, anchor="end", mono=True)

    s.text(
        pc_x + 18,
        pc_y + 255,
        "Step-14 loss parity: 11.49734 B200 / 11.49684 H100 vs 11.4981 ref",
        11.0,
        c["ink3"],
        mono=True,
    )

    # ======================================================================
    # Panel D (Bottom-Right): Live H100 Post-Training & Seccomp (hairline list, NO nested boxes)
    # ======================================================================
    pd_x, pd_y, pd_w, pd_h = 528, 518, 484, 268
    s.card(pd_x, pd_y, pd_w, pd_h)
    s.card_header(pd_x, pd_y, pd_w, "Live H100 Post-Training & Sandbox", "510M-A160M \u00b7 sm_90")

    stages = (
        ("Stage 2 \u00b7 KoraFlash MTP", "PASS", green, c["green_fill"], "Init & resume verified \u00b7 61/96 rollout tokens accepted"),
        ("Stage 3 \u00b7 SFT Bit-Exact Resume", "EXACT", green, c["green_fill"], "Reload loss 5.78502 / 5.87123 identical across ckpt"),
        ("Stage 4 \u00b7 Dr.GRPO RLVR (FP32)", "0 FLIPS", green, c["green_fill"], "0 / 7,824 MoE flips \u00b7 5.25e-6 logp \u00b7 13.46 GiB VRAM"),
        ("Linux libseccomp2 Sandbox", "5 / 5", amber, c["amber_fill"], "HumanEval/129 & MBPP/367 pass \u00b7 import os rejected"),
    )
    for i, (st_title, st_badge, acc, fl, st_desc) in enumerate(stages):
        ry = pd_y + 62 + i * 44
        if i > 0:
            s.line(pd_x + 16, ry - 18, pd_x + pd_w - 16, ry - 18, c["hair"], sw=1.0)
        s.text(pd_x + 18, ry, st_title, 12.0, c["ink"], weight=600)
        s.pill(pd_x + pd_w - 16, ry - 4, st_badge, fl, acc, size=11.0)
        s.text(pd_x + 18, ry + 17, st_desc, 11.0, c["ink3"], mono=True)

    s.line(pd_x + 16, pd_y + 232, pd_x + pd_w - 16, pd_y + 232, c["hair"], sw=1.0)
    s.text(
        pd_x + 18,
        pd_y + 255,
        "CPU audits: 35/35 pretrain + 9/9 post-train PASS \u00b7 10B\u201345B pending",
        11.0,
        c["ink2"],
        mono=True,
    )

    # Seamless canvas footer
    s.text(
        28,
        H - 18,
        "1 GiB arms: 25.43M stored / 13.63M active (direct layout, seed 4829, 0 doc repeats) \u00b7 Flagship 510M: 510.42M stored / 160.06M active",
        11.0,
        c["ink3"],
    )
    return s.render()
