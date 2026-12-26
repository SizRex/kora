#!/usr/bin/env python3
"""Publication-grade architectural mechanism SVG builders for Kora v3.0.

Provides two reusable light/dark SVG figure builders designed to plug directly
into ``render_diagrams.py`` without circular imports:

    build_v30_decoder_block(theme, svg_cls=None) -> str
    build_tri_memory_mechanics(theme, svg_cls=None) -> str

Standalone CLI usage (from docs/diagrams/ or repo root):
    python _arch_core_svgs.py --write     write the 4 SVGs after full verification
    python _arch_core_svgs.py --verify    validate generated SVGs without writing
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

OUT = Path(__file__).resolve().parent

MINUS = "\u2212"

# Exact glyph-width metrics matching render_diagrams.py for layout sizing.
_GLYPHS = (
    ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`'
    'abcdefghijklmnopqrstuvwxyz{|}~\u2013\u2014\u2212\xd7\xb7\u2192\u2190'
    '\u2191\u2193\u03bb\xb2\xb3\u2295\u2264\u2265\u2016\u2082\u2026\u2019'
    '\u0394\u221a\u2211\u2248\xb1\u03b3\u03c3\u03a3'
)
_W_REG = [
    278, 284, 392, 591, 556, 889, 800, 230, 333, 333, 417, 684, 278, 400,
    278, 390, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278,
    684, 684, 684, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278,
    500, 667, 556, 898, 748, 778, 667, 778, 722, 667, 611, 722, 667, 944,
    667, 667, 611, 302, 379, 302, 684, 556, 333, 556, 588, 500, 589, 556,
    313, 589, 566, 242, 242, 500, 242, 861, 566, 586, 588, 589, 348, 500,
    339, 566, 500, 723, 500, 500, 500, 334, 260, 334, 684, 556, 1000, 684,
    684, 333, 1000, 1000, 500, 500, 500, 366, 366, 750, 685, 685, 459, 750,
    1000, 229, 668, 650, 713, 685, 684, 560, 600, 650,
]
_W_BOLD = [
    278, 333, 493, 592, 575, 889, 850, 293, 369, 369, 455, 707, 278, 404,
    278, 443, 575, 575, 575, 575, 576, 575, 575, 575, 575, 575, 333, 333,
    707, 707, 707, 611, 975, 722, 722, 722, 737, 667, 611, 778, 766, 317,
    556, 722, 611, 957, 790, 778, 667, 778, 722, 667, 611, 723, 667, 1005,
    667, 667, 611, 369, 436, 369, 707, 556, 333, 556, 620, 556, 619, 556,
    383, 619, 611, 284, 284, 559, 284, 916, 611, 611, 620, 619, 398, 556,
    389, 611, 556, 797, 556, 556, 500, 389, 326, 389, 707, 556, 1000, 707,
    707, 333, 1000, 1000, 500, 500, 556, 404, 404, 750, 708, 708, 596, 750,
    1000, 290, 719, 650, 713, 708, 707, 600, 640, 690,
]
_REG = dict(zip(_GLYPHS, _W_REG))
_BOLD = dict(zip(_GLYPHS, _W_BOLD))
_SAFETY = 1.04
_RICH = re.compile(r"([_^])\{([^}]*)\}")


def _parse_rich(s: str) -> list[tuple[str, str]]:
    runs: list[tuple[str, str]] = []
    pos = 0
    for m in _RICH.finditer(s):
        if m.start() > pos:
            runs.append((s[pos:m.start()], ""))
        runs.append((m.group(2), "sub" if m.group(1) == "_" else "sup"))
        pos = m.end()
    if pos < len(s):
        runs.append((s[pos:], ""))
    return runs


def _text_width(s: str, size: float, weight: int = 400) -> float:
    table = _BOLD if weight >= 600 else _REG
    total = 0.0
    for chunk, kind in _parse_rich(s):
        scale = 0.80 if kind else 1.0
        total += sum(table.get(ch, 640) for ch in chunk) * size * scale / 1000.0
    return total * _SAFETY


def _resolve_svg_cls(svg_cls):
    if svg_cls is not None:
        return svg_cls
    if str(OUT) not in sys.path:
        sys.path.insert(0, str(OUT))
    import render_diagrams  # pylint: disable=import-outside-toplevel
    return render_diagrams.Svg


# ---------------------------------------------------------------------------
# Local design-system primitives (100% consistent with render_diagrams.py)
# ---------------------------------------------------------------------------


def _stage(s, x, y, w, h) -> None:
    s.rect(x, y, w, h, s.c["stage"], rx=8)


def _panel(s, x, y, w, h, title=None, meta=None) -> None:
    s.rect(x, y, w, h, s.c["panel"], rx=6)
    meta_w = 0.0
    if meta:
        meta_w = s.text(x + w - 14, y + 23, meta, 11.0, s.c["ink3"], 500, anchor="end", tabular=True)
    if title:
        s.text(x + 14, y + 23, title, 13.5, s.c["ink"], 700, max_w=w - 36 - meta_w)


def _badge(s, x_right, y_mid, label, fill, ink, stroke=None, size=11.0) -> float:
    w = _text_width(label, size, 700) + 14
    h = 20
    s.rect(x_right - w, y_mid - h / 2, w, h, fill, stroke, sw=1.0 if stroke else 0.0, rx=10)
    s.text(x_right - w / 2, y_mid + 3.8, label, size, ink, 700, anchor="middle")
    return w


def _pill_center(s, cx, y_mid, label, fill, ink, stroke=None, size=11.0, h=20.0, pad_x=8.0) -> float:
    w = _text_width(label, size, 600) + 2 * pad_x
    s.rect(cx - w / 2, y_mid - h / 2, w, h, fill, stroke, sw=1.0 if stroke else 0.0, rx=h / 2)
    s.text(cx, y_mid + 3.8, label, size, ink, 600, anchor="middle")
    return w


def _header_legend(s, x_right, y, items) -> None:
    cx = x_right
    for label, col in reversed(items):
        tw = _text_width(label, 11.5, 600)
        s.text(cx, y, label, 11.5, s.c["ink2"], 600, anchor="end")
        s.circle(cx - tw - 8, y - 4, 4.2, col)
        cx -= tw + 26


def _arrow(s, pts, color=None, size=6.5, sw=1.5, dash=None) -> None:
    s.path(pts, color or s.c["line"], sw=sw, arrow=size, dash=dash)


def _dot(s, x, y, color, r=2.8) -> None:
    s.circle(x, y, r, color)


def _plus_node(s, x, y, r=10.0) -> None:
    s.circle(x, y, r, s.c["card"], s.c["line"], sw=1.5)
    s.path([(x - r + 4.2, y), (x + r - 4.2, y)], s.c["line"], sw=1.5)
    s.path([(x, y - r + 4.2), (x, y + r - 4.2)], s.c["line"], sw=1.5)


def _box(
    s, x, y, w, h, title, *subs,
    fill_key="card", stroke_key="blue", title_key="blue", sub_key="ink2",
    size=12.5, sub_size=11.0, pad=8, weight=700, rx=5.0, sw=1.4, dash=None, gap_extra=4.8,
):
    c = s.c
    fill = c[fill_key]
    stroke = c[stroke_key] if stroke_key else None
    tcol = c[title_key]
    scol = c[sub_key]
    s.rect(x, y, w, h, fill, stroke, sw=sw, rx=rx, dash=dash)
    lines = [(title, size, weight, tcol)]
    for sub in subs:
        if isinstance(sub, tuple):
            txt = sub[0]
            ink = c[sub[1]]
            fw = sub[2] if len(sub) > 2 else 400
        else:
            txt, ink, fw = sub, scol, 400
        lines.append((txt, sub_size, fw, ink))
    gaps = [ln[1] + gap_extra for ln in lines[1:]]
    block = 0.72 * size + sum(gaps)
    base = y + h / 2 - block / 2 + 0.72 * size
    for i, (txt, fs, fw, ink) in enumerate(lines):
        if i:
            base += gaps[i - 1]
        s.text(x + w / 2, base, txt, fs, ink, fw, anchor="middle", max_w=w - 2 * pad)


# ---------------------------------------------------------------------------
# Figure A: Inside a Kora v3.0 Sparse Decoder Block
# ---------------------------------------------------------------------------

DECODER_BLOCK_DESC = (
    "Architectural diagram tracing exact top-to-bottom two-stream tensor flow inside one Kora v3.0 "
    "sparse decoder block, annotated with 510M-A160M flagship (14 layers, width 768) and 103.8M arena "
    "(12 layers, width 512) shapes. On the left, two parallel residual rails (Stream 0 Local/Syntax and "
    "Stream 1 Deep/Semantic, tensor shape [B, T, 2, d]) pass through Sinkhorn-exact doubly-stochastic "
    "mHC2 read and mix-write gates at each sub-block without residual collapse. In the center, a "
    "pre-block hook injects DepthRoute, SkipHashEngram (L1, L10), and SharedSemBank; Sub-Block 1 runs "
    "RMSNorm, 4-tap BOS-reset causal CanonConv, and Grouped-Query Attention (12Q:4KV at 510M or 8Q:4KV "
    "at 103M, head width 64) with Q/K RMSNorm, 50% Partial RoPE, Layer-0 V0 value residual, and "
    "per-head sigmoid OutputGate; Sub-Block 2 runs RMSNorm, 4-tap CanonConv, and a parallel split "
    "summing an always-on shared ReLU-squared FFN with a loss-free EMA-biased Top-2 sparse ReLU-squared "
    "MoE (2 of 24 experts width 864 at 510M, or 2 of 12 width 576 at 103M). On the right, the "
    "DepthRoute bus maintains stride-3 RMS-normalized anchors (L0, L3, L6, L9, plus L12 at 510M) for "
    "attention-over-depth and feeds DepthBackout, which subtracts early-layer unigram drift right "
    "before final RMSNorm and the tied LM head. A bottom summary strip compares active versus stored "
    "parameters and BF16 KV-cache size for 510M-A160M (160.1M active, 510.4M stored, 59.8 MB at 4K) "
    "and 103.8M-A56.6M (56.6M active, 103.8M stored, 12.8 MB at 1K)."
)


def build_v30_decoder_block(theme: str, svg_cls=None) -> str:
    """Build Kora v3.0 Sparse Decoder Block SVG for theme ('light' or 'dark')."""
    Svg = _resolve_svg_cls(svg_cls)
    W, H = 1000, 824
    title = "Inside a Kora v3.0 Sparse Decoder Block"
    subtitle = (
        "Exact two-stream tensor flow through one routed layer \u2014 "
        "shown with 510M-A160M flagship and 103.8M arena shapes"
    )
    s = Svg("v30block", W, H, theme, title, DECODER_BLOCK_DESC)
    c = s.c
    blue, green, amber, line = c["blue"], c["green"], c["amber"], c["line"]

    # Header & stage
    s.text(32, 41, title, 22.0, c["ink"], 700, max_w=540)
    _header_legend(s, W - 32, 39, (
        ("Compute", blue),
        ("Memory / Depth", green),
        ("Stream 1 / MoE", amber),
    ))
    s.text(32, 65, subtitle, 12.5, c["ink2"], max_w=W - 64)
    _stage(s, 24, 82, W - 48, 706)
    s.text(
        32, H - 15,
        "Verified against model_510m.py (510.4M/A160.1M, 14L) and v11_frontier.py "
        "(103.8M/A56.6M, 12L) \u00b7 zero inference overhead from v3.0 dynamics",
        11.0, c["ink3"], max_w=W - 64,
    )

    # Column geometry (x=40..960, total width=920)
    lx0, lw = 40, 178
    rx0, rx1 = 84, 174              # Two parallel residual rails inside left highway
    cx0, cw = 234, 490
    dx0, dw = 740, 220

    # ---- Left Highway Panel (x=40..218, y=94..704) ------------------------
    _panel(s, lx0, 94, lw, 610, "Two-Stream mHC2")
    s.text(lx0 + lw / 2, 133, "Residual rails [B, T, 2, d]", 11.0, c["ink2"], 500,
           anchor="middle", max_w=lw - 14)

    # Vertical rails drawn first so mHC2 cards cleanly overlay them
    s.path([(rx0, 186), (rx0, 668)], blue, sw=2.6)
    s.path([(rx1, 186), (rx1, 668)], amber, sw=2.6)
    for ty in (298, 434, 548):
        _arrow(s, [(rx0, ty - 6), (rx0, ty + 6)], blue, size=5.5, sw=2.2)
        _arrow(s, [(rx1, ty - 6), (rx1, ty + 6)], amber, size=5.5, sw=2.2)

    # Input state card
    _box(
        s, lx0 + 8, 142, lw - 16, 46,
        "Input x_{0}, x_{1}",
        ("510M: 768 \u00b7 103M: 512", "ink2"),
        fill_key="card", stroke_key="line", title_key="ink", size=12.0, sub_size=11.0,
        rx=5, sw=1.5, pad=6,
    )
    # Stream role pills on the two rails
    _pill_center(s, rx0, 202, "x_{0} Local", c["blue_fill"], blue, stroke=blue, size=11.0, h=19, pad_x=5)
    _pill_center(s, rx1, 202, "x_{1} Deep", c["amber_fill"], amber, stroke=amber, size=11.0, h=19, pad_x=5)

    # Output state card at bottom of highway
    _box(
        s, lx0 + 8, 670, lw - 16, 28,
        "Out x_{0}, x_{1} [B, T, 2, d]",
        fill_key="endpoint", stroke_key="endpoint_stroke", title_key="on_endpoint",
        size=11.5, rx=5, sw=1.2, pad=5,
    )

    # ---- Center Top: Pre-Block Depth & Memory Hook (y=94..158) ------------
    hook_x, hook_y, hook_w, hook_h = cx0, 94, cw, 64
    s.rect(hook_x, hook_y, hook_w, hook_h, c["green_fill"], green, sw=1.5, rx=6)
    s.text(hook_x + 14, hook_y + 20, "Pre-Block Depth & Memory Hook", 12.5, green, 700, max_w=250)
    _badge(s, hook_x + hook_w - 10, hook_y + 17, "adds \u0394 to x_{0}, x_{1}",
           c["card"], green, stroke=green, size=11.0)
    s.text(
        hook_x + 14, hook_y + 38,
        "Reads h = 0.6\u00b7x_{0} + 0.4\u00b7x_{1} \u2192 DepthRoute (L1+) + SkipHashEngram (L1, L10)",
        11.0, c["ink"], 500, max_w=hook_w - 28,
    )
    s.text(
        hook_x + 14, hook_y + 53,
        "+ SharedSemBank (510M: L3, L7, L10 \u00b7 103M: L3, L6, L9) \u2192 broadcast to rails",
        11.0, c["ink2"], 400, max_w=hook_w - 28,
    )
    # Right DepthRoute -> Pre-Block Hook -> Input rails (zero crossings)
    _arrow(s, [(dx0, 148), (hook_x + hook_w, 148)], green, size=6.0, sw=1.6)
    _arrow(s, [(hook_x, 152), (lx0 + lw - 8, 152)], green, size=6.0, sw=1.6)

    # ---- Center Sub-Block 1: Causal Attention Branch (y=170..412) ---------
    sb1_y, sb1_h = 170, 242
    _panel(s, cx0, sb1_y, cw, sb1_h, "Sub-Block 1 \u00b7 Attention Branch", "d_{h} = 64 \u00b7 BOS-isolated")

    # mHC2 Read #1 (aligned with Row 1A y=218..264)
    r1_y, r1_h = 218, 46
    r1_mid = r1_y + r1_h / 2
    _box(
        s, lx0 + 8, r1_y, lw - 16, r1_h,
        "mHC2 Read",
        ("h = a\u00b7x_{0} + (1\u2212a)\u00b7x_{1}", "ink2"),
        fill_key="card", stroke_key="blue", title_key="blue", size=12.0, sub_size=11.0,
        rx=5, sw=1.5, pad=5,
    )
    _arrow(s, [(lx0 + lw - 8, r1_mid), (cx0 + 14, r1_mid)], blue, size=6.5, sw=1.6)

    # Row 1A: RMSNorm -> 4-Tap Causal CanonConv
    n1_x, n1_w = cx0 + 14, 92
    cc1_x, cc1_w = n1_x + n1_w + 18, cw - 28 - n1_w - 18
    _box(
        s, n1_x, r1_y, n1_w, r1_h,
        "RMSNorm",
        ("pre-attn", "ink3"),
        fill_key="card", stroke_key="neutral", title_key="ink", size=12.0, sub_size=11.0,
        rx=5, sw=1.4, pad=5,
    )
    _arrow(s, [(n1_x + n1_w, r1_mid), (cc1_x, r1_mid)], line, size=6.0, sw=1.5)
    _box(
        s, cc1_x, r1_y, cc1_w, r1_h,
        "4-Tap Causal CanonConv",
        ("Lags (t, t\u22121, t\u22122, t\u22123) \u00b7 reset at <|bos|>", "ink2"),
        fill_key="card", stroke_key="blue", title_key="blue", size=12.5, sub_size=11.0,
        rx=5, sw=1.5, pad=8,
    )

    # Arrow down into GQA container
    gqa_x, gqa_y, gqa_w, gqa_h = cx0 + 14, 276, cw - 28, 126
    _arrow(s, [(cc1_x + cc1_w / 2, r1_y + r1_h), (cc1_x + cc1_w / 2, gqa_y)], line, size=6.0, sw=1.5)

    # GQA Container
    s.rect(gqa_x, gqa_y, gqa_w, gqa_h, c["card"], blue, sw=1.6, rx=6)
    s.text(gqa_x + 12, gqa_y + 20, "Grouped-Query Attention (GQA)", 12.5, blue, 700, max_w=230)
    s.text(gqa_x + gqa_w - 12, gqa_y + 20, "510M: 12Q:4KV \u00b7 103M: 8Q:4KV", 11.0, c["ink3"], 500,
           anchor="end", tabular=True, max_w=210)
    s.path([(gqa_x + 10, gqa_y + 28), (gqa_x + gqa_w - 10, gqa_y + 28)], c["hair"], sw=1.0)

    # 2x2 inner mechanism tiles inside GQA
    tw, th, tgx, tgy = 215, 39, 12, 8
    tx_l, tx_r = gqa_x + 10, gqa_x + 10 + tw + tgx
    ty_t, ty_b = gqa_y + 35, gqa_y + 35 + th + tgy
    _box(
        s, tx_l, ty_t, tw, th,
        "Q / K RMSNorm",
        ("Stabilizes attention logits", "ink2"),
        fill_key="blue_fill", stroke_key="blue", title_key="blue", size=11.5, sub_size=11.0,
        rx=4, sw=1.1, pad=5, gap_extra=3.4,
    )
    _box(
        s, tx_r, ty_t, tw, th,
        "50% Partial RoPE",
        ("50% rotary + 50% NoPE dims", "ink2"),
        fill_key="blue_fill", stroke_key="blue", title_key="blue", size=11.5, sub_size=11.0,
        rx=4, sw=1.1, pad=5, gap_extra=3.4,
    )
    _box(
        s, tx_l, ty_b, tw, th,
        "V0 Value Residual",
        ("V = lerp(V_{l}, V_{0}) from L0", "ink2"),
        fill_key="green_fill", stroke_key="green", title_key="green", size=11.5, sub_size=11.0,
        rx=4, sw=1.1, pad=5, gap_extra=3.4,
    )
    _box(
        s, tx_r, ty_b, tw, th,
        "Sigmoid OutputGate",
        ("g = \u03c3(W_{g}z) \u00b7 suppresses sinks", "ink2"),
        fill_key="amber_fill", stroke_key="amber", title_key="amber", size=11.5, sub_size=11.0,
        rx=4, sw=1.1, pad=5, gap_extra=3.4,
    )

    # mHC2 Mix & Write #1 (aligned dead-straight with lower GQA output y=343..403)
    w1_y, w1_h = 343, 60
    w1_mid = w1_y + w1_h / 2
    _arrow(s, [(gqa_x, w1_mid), (lx0 + lw - 8, w1_mid)], blue, size=6.5, sw=1.6)
    s.text(226, w1_mid - 7, "\u0394", 11.5, blue, 700, anchor="middle")
    _box(
        s, lx0 + 8, w1_y, lw - 16, w1_h,
        "mHC2 Mix & Write",
        ("Sinkhorn 2\u00d72 H_{res} (p, 1\u2212p)", "ink2"),
        ("+ w_{0}\u0394, w_{1}\u0394 \u00b7 \u2016H_{res}\u2016_{2}\u22641", "ink2"),
        fill_key="blue_fill", stroke_key="blue", title_key="blue", size=11.5, sub_size=11.0,
        rx=5, sw=1.5, pad=4, gap_extra=4.4,
    )

    # ---- Center Sub-Block 2: Shared FFN + Sparse MoE (y=424..704) ---------
    sb2_y, sb2_h = 424, 280
    _panel(s, cx0, sb2_y, cw, sb2_h, "Sub-Block 2 \u00b7 Shared FFN + Top-2 MoE",
           "510M: L2\u2013L13 \u00b7 103M: L2\u2013L9")

    # mHC2 Read #2 (aligned with Row 2A y=458..504)
    r2_y, r2_h = 458, 46
    r2_mid = r2_y + r2_h / 2
    _box(
        s, lx0 + 8, r2_y, lw - 16, r2_h,
        "mHC2 Read",
        ("h = a\u00b7x_{0} + (1\u2212a)\u00b7x_{1}", "ink2"),
        fill_key="card", stroke_key="amber", title_key="amber", size=12.0, sub_size=11.0,
        rx=5, sw=1.5, pad=5,
    )
    _arrow(s, [(lx0 + lw - 8, r2_mid), (cx0 + 14, r2_mid)], amber, size=6.5, sw=1.6)

    # Row 2A: RMSNorm -> 4-Tap Causal CanonConv
    _box(
        s, n1_x, r2_y, n1_w, r2_h,
        "RMSNorm",
        ("pre-FFN", "ink3"),
        fill_key="card", stroke_key="neutral", title_key="ink", size=12.0, sub_size=11.0,
        rx=5, sw=1.4, pad=5,
    )
    _arrow(s, [(n1_x + n1_w, r2_mid), (cc1_x, r2_mid)], line, size=6.0, sw=1.5)
    _box(
        s, cc1_x, r2_y, cc1_w, r2_h,
        "4-Tap Causal CanonConv",
        ("Lags (t, t\u22121, t\u22122, t\u22123) \u00b7 reset at <|bos|>", "ink2"),
        fill_key="card", stroke_key="blue", title_key="blue", size=12.5, sub_size=11.0,
        rx=5, sw=1.5, pad=8,
    )

    # Parallel split into Shared Dense FFN & Sparse Top-2 MoE
    sh_x, sh_w = cx0 + 14, 184
    mo_x, mo_w = sh_x + sh_w + 16, cw - 28 - sh_w - 16
    sh_cx, mo_cx = sh_x + sh_w / 2, mo_x + mo_w / 2
    fork_y = 515
    cc2_cx = cc1_x + cc1_w / 2

    s.path([(cc2_cx, r2_y + r2_h), (cc2_cx, fork_y)], line, sw=1.5)
    s.path([(sh_cx, fork_y), (mo_cx, fork_y)], line, sw=1.5)
    _dot(s, cc2_cx, fork_y, line, r=2.6)
    _arrow(s, [(sh_cx, fork_y), (sh_cx, 524)], blue, size=6.0, sw=1.5)
    _arrow(s, [(mo_cx, fork_y), (mo_cx, 524)], amber, size=6.0, sw=1.5)

    # Left parallel card: Shared Dense FFN (y=524..616, h=92)
    _box(
        s, sh_x, 524, sh_w, 92,
        "Shared Dense FFN",
        ("Always-on ReLU\u00b2 baseline", "blue", 600),
        ("ReLU\u00b2(z W_{up}) W_{down}", "ink"),
        ("510M: 1,440 \u00b7 103M: 1,152", "ink2"),
        fill_key="blue_fill", stroke_key="blue", title_key="blue", size=12.5, sub_size=11.0,
        rx=5, sw=1.5, pad=6, gap_extra=3.8,
    )

    # Right parallel stack: Router (524..562) -> Top-2 Experts (571..617)
    _box(
        s, mo_x, 524, mo_w, 38,
        "Sparse Top-2 MoE Router",
        ("Loss-free EMA bias \u00b7 0 aux loss", "ink2"),
        fill_key="amber_fill", stroke_key="amber", title_key="amber", size=12.0, sub_size=11.0,
        rx=5, sw=1.5, pad=6, gap_extra=2.8,
    )
    _arrow(s, [(mo_cx, 562), (mo_cx, 571)], amber, size=6.0, sw=1.5)
    _box(
        s, mo_x, 571, mo_w, 46,
        "Top-2 Routed Experts \u00b7 ReLU\u00b2",
        ("510M: 2/24\u00d7864 \u00b7 103M: 2/12\u00d7576", "ink", 600),
        fill_key="card", stroke_key="amber", title_key="amber", size=12.0, sub_size=11.0,
        rx=5, sw=1.5, pad=6, gap_extra=3.2,
    )

    # Clean zero-crossing sum directly below Shared FFN -> straight LEFT into mHC2 Mix & Write #2
    sum_x, sum_y = sh_cx, 636
    _arrow(s, [(sh_cx, 616), (sum_x, sum_y - 10)], blue, size=5.5, sw=1.5)
    _arrow(s, [(mo_cx, 617), (mo_cx, sum_y), (sum_x + 10, sum_y)], amber, size=5.5, sw=1.5)
    _plus_node(s, sum_x, sum_y, r=10.0)
    s.text((sum_x + 10 + mo_cx) / 2, sum_y - 7, "2\u00b7\u2211 p_{k} E_{k}(z)  (weighted sum)",
           11.0, c["ink2"], 500, anchor="middle", max_w=200)

    # mHC2 Mix & Write #2 (Left highway y=605..663, mid=634, arrow hits dead-center at y=636!)
    w2_y, w2_h = 605, 58
    _arrow(s, [(sum_x - 10, sum_y), (lx0 + lw - 8, sum_y)], amber, size=6.5, sw=1.6)
    s.text(226, sum_y - 7, "\u0394", 11.5, amber, 700, anchor="middle")
    _box(
        s, lx0 + 8, w2_y, lw - 16, w2_h,
        "mHC2 Mix & Write",
        ("Doubly-stochastic 2\u00d72 mix", "ink2"),
        ("+ w_{0}\u0394, w_{1}\u0394 \u00b7 no collapse", "ink2"),
        fill_key="amber_fill", stroke_key="amber", title_key="amber", size=11.5, sub_size=11.0,
        rx=5, sw=1.5, pad=4, gap_extra=4.2,
    )

    # Clean note bar at bottom of Sub-Block 2 (y=666..694)
    s.rect(cx0 + 14, 666, cw - 28, 28, c["card"], c["hair"], sw=1.1, rx=4)
    s.text(
        cx0 + cw / 2, 684,
        "Dense prelude L0\u2013L1 (3,168 / 2,304) omits router \u00b7 L2+ runs Shared + Top-2 MoE",
        11.0, c["ink2"], 500, anchor="middle", max_w=cw - 40,
    )

    # ---- Right Rail: Cross-Layer DepthRoute & DepthBackout (x=740..960) ---
    _panel(s, dx0, 94, dw, 610, "Cross-Layer Depth", "stride 3")
    s.text(dx0 + 14, 134, "RMS-normalized depth anchors", 11.0, c["ink2"], 500, max_w=dw - 28)

    # Vertical green anchor rail + 5 stride-3 anchor nodes
    bus_x = dx0 + 26
    anchors = (
        ("L0", "Embed + V0 source", 162, False),
        ("L3", "Early-mid anchor", 204, False),
        ("L6", "Mid-depth anchor", 246, False),
        ("L9", "Upper-mid anchor", 288, False),
        ("L12", "510M 5th anchor", 330, True),
    )
    s.path([(bus_x, 148), (bus_x, 330)], green, sw=2.0)
    s.path([(dx0, 148), (bus_x, 148)], green, sw=1.6)
    _dot(s, bus_x, 148, green, r=3.0)

    for tag, desc, ay, is_510_only in anchors:
        _dot(s, bus_x, ay, green, r=3.6)
        s.path([(bus_x, ay), (bus_x + 12, ay)], green, sw=1.4)
        bx, bw_a, bh_a = bus_x + 12, dw - 52, 32
        s.rect(
            bx, ay - bh_a / 2, bw_a, bh_a,
            c["card"] if is_510_only else c["green_fill"], green,
            sw=1.2, rx=4, dash="4 3" if is_510_only else None,
        )
        s.text(bx + 10, ay + 4, tag, 11.5, green, 700, max_w=32)
        s.text(bx + 42, ay + 4, desc, 11.0, c["ink2"], 400, max_w=bw_a - 48)

    # Attention-over-Depth card (y=360..464, h=104)
    dr_x, dr_y, dr_w, dr_h = dx0 + 14, 360, dw - 28, 104
    _arrow(s, [(bus_x, 330), (bus_x, dr_y)], green, size=6.0, sw=1.6)
    _box(
        s, dr_x, dr_y, dr_w, dr_h,
        "DepthRoute Attention",
        ("Attends over saved anchors", "ink", 600),
        ("+ learned identity/null lane", "ink2"),
        ("h \u2190 w_{0}\u00b7h + \u2016h\u2016\u00b7\u2211 w_{k}a_{k}", "green", 600),
        ("Feeds deeper blocks L1+", "ink3"),
        fill_key="card", stroke_key="green", title_key="green", size=12.0, sub_size=11.0,
        rx=5, sw=1.5, pad=6, gap_extra=3.8,
    )

    # Arrow from DepthRoute down into DepthBackout
    bo_y, bo_h = 484, 136
    _arrow(s, [(dx0 + dw / 2, dr_y + dr_h), (dx0 + dw / 2, bo_y)], green, size=6.0, sw=1.6)
    s.rect(dr_x, bo_y, dr_w, bo_h, c["amber_fill"], amber, sw=1.5, rx=6)
    s.text(dr_x + 10, bo_y + 21, "DepthBackout", 12.5, amber, 700, max_w=110)
    _badge(s, dr_x + dr_w - 8, bo_y + 17, "pre-LM", c["card"], amber, stroke=amber, size=11.0)
    bo_lines = (
        ("Subtracts early-layer", c["ink"], 600),
        ("unigram drift before head:", c["ink"], 600),
        ("h = \u03b2\u00b7x_{0} + (1\u2212\u03b2)\u00b7x_{1}", c["ink2"], 500),
        ("RMSNorm(h \u2212 \u03c1\u00b7\u2211 \u03bb_{k}a_{k})", amber, 700),
        ("3 taps (L3, L6, L9) + 1 \u03b2", c["ink2"], 400),
    )
    for i, (txt, col, fw) in enumerate(bo_lines):
        s.text(dr_x + dr_w / 2, bo_y + 42 + i * 18.0, txt, 11.0, col, fw,
               anchor="middle", max_w=dr_w - 14)

    # Final Tied LM Head endpoint card (y=640..696)
    lm_y, lm_h = 640, 56
    _arrow(s, [(dx0 + dw / 2, bo_y + bo_h), (dx0 + dw / 2, lm_y)], line, size=6.0, sw=1.6)
    _box(
        s, dr_x, lm_y, dr_w, lm_h,
        "Tied LM Head",
        ("510M: 32,768 vocab", "on_endpoint2"),
        ("103M: 16,384 vocab", "on_endpoint2"),
        fill_key="endpoint", stroke_key="endpoint_stroke", title_key="on_endpoint",
        size=12.5, sub_size=11.0, rx=5, sw=1.2, pad=6, gap_extra=3.4,
    )

    # ---- Bottom Cost Callout Strip (x=40..960, y=716..776) ----------------
    sy, sh = 716, 60
    s.rect(40, sy, 920, sh, c["band"], rx=6)
    # Left card: 510M Flagship
    c1x, c1w = 50, 444
    s.rect(c1x, sy + 7, c1w, sh - 14, c["card"], c["hair"], sw=1.1, rx=5)
    s.rect(c1x, sy + 13, 4, sh - 26, blue, rx=2)
    s.text(c1x + 14, sy + 26, "510M-A160M Flagship  (14L \u00b7 d=768 \u00b7 12Q:4KV)",
           12.0, blue, 700, tabular=True, max_w=c1w - 22)
    s.text(c1x + 14, sy + 44, "160.1M active / 510.4M stored \u00b7 24 experts (top-2) \u00b7 59.8 MB KV @ 4K",
           11.0, c["ink2"], 500, tabular=True, max_w=c1w - 22)

    # Right card: 103.8M Arena
    c2x, c2w = 506, 444
    s.rect(c2x, sy + 7, c2w, sh - 14, c["card"], c["hair"], sw=1.1, rx=5)
    s.rect(c2x, sy + 13, 4, sh - 26, green, rx=2)
    s.text(c2x + 14, sy + 26, "103.8M-A56.6M Arena  (12L \u00b7 d=512 \u00b7 8Q:4KV)",
           12.0, green, 700, tabular=True, max_w=c2w - 22)
    s.text(c2x + 14, sy + 44, "56.6M active / 103.8M stored \u00b7 12 experts (top-2) \u00b7 12.8 MB KV @ 1K",
           11.0, c["ink2"], 500, tabular=True, max_w=c2w - 22)

    return s.render()


# ---------------------------------------------------------------------------
# Figure B: How Kora's Tri-Memory System Works
# ---------------------------------------------------------------------------

TRI_MEMORY_DESC = (
    "Architectural mechanism diagram showing how Kora's Tri-Memory system processes a single token x_t "
    "across three orthogonal memory timescales before merging at the output. Column 1 shows Static "
    "Lexical Memory (SkipHashEngram at L1 and L10): the local window (x_{t-2}, x_{t-1}, x_t) feeds "
    "8 deterministic hash heads (3 bigram, 3 trigram, 2 skip-bigram, zero attention cost) into O(1) "
    "embedding lookups (8 times 16-d concatenated to 128-d) and a gated residual write that absorbs "
    "idioms, syntax, and frequent phrases so MoE focuses on reasoning. Column 2 shows Parametric "
    "Semantic Memory (SharedSemBank, read at L3, L6, L9 at 103.8M or L3, L7, L10 at 510M): hidden "
    "query q_t splits into two compact subkey tables (K1 and K2 of size 64 at 103M or 128 at 510M) "
    "using Cartesian LatinXOR addressing (64x64 = 4,096 or 128x128 = 16,384 virtual slots at 2xN "
    "key cost), top-8 additive candidate reranking with XOR correction, top-4 softmax weighted value "
    "reads, and gated residual write; a Kora v3.0 badge notes Adaptive Semantic Reg curing collapse "
    "from 22.4/64 to 64/64 peak active keys. Column 3 shows Dynamic Context Copy Memory (DualCopyDoc "
    "Pointer-Generator at the output head): two independent Witness heads score same-document prior "
    "tokens strictly reset at <|bos|> (0.0 cross-document leak) to form copy distribution P_copy(y_t), "
    "modulated by a detached ConfidenceGuard gate lambda_t in [0, 1]. A bottom synthesis banner fuses "
    "the trunk tied LM head distribution P_vocab(y_t) and P_copy(y_t) via P(y_t | x_{<=t}) = "
    "(1 - lambda_t) * P_vocab(y_t) + lambda_t * P_copy(y_t), followed by a three-pill contrast strip "
    "comparing O(1) Static N-grams, O(128) Shared Concept Bank, and O(T) Exact In-Context Recall."
)


def build_tri_memory_mechanics(theme: str, svg_cls=None) -> str:
    """Build Kora Tri-Memory Mechanics SVG for theme ('light' or 'dark')."""
    Svg = _resolve_svg_cls(svg_cls)
    W, H = 1000, 816
    title = "How Kora's Tri-Memory System Works"
    subtitle = (
        "Three orthogonal memory timescales \u2014 static O(1) lexical hashing, "
        "shared product-key semantics, and document-scoped verbatim copying"
    )
    s = Svg("trimem", W, H, theme, title, TRI_MEMORY_DESC)
    c = s.c
    blue, green, amber, line = c["blue"], c["green"], c["amber"], c["line"]

    # Header & stage
    s.text(32, 41, title, 22.0, c["ink"], 700, max_w=540)
    _header_legend(s, W - 32, 39, (
        ("Static Lexical", amber),
        ("Semantic Bank", green),
        ("Dynamic Copy", blue),
    ))
    s.text(32, 65, subtitle, 12.5, c["ink2"], max_w=W - 64)
    _stage(s, 24, 82, W - 48, 698)
    s.text(
        32, H - 15,
        "All three paths maintain strict 0.0 future causal leak and 0.0 cross-<|bos|> document leak "
        "\u00b7 verified in model_510m.py and v30_arms.py",
        11.0, c["ink3"], max_w=W - 64,
    )

    # Column geometry (x=40..960, w=920: 294 + 16 + 300 + 16 + 294)
    c1x, c1w = 40, 294
    c2x, c2w = 350, 300
    c3x, c3w = 666, 294
    cx1, cx2, cx3 = c1x + c1w / 2, c2x + c2w / 2, c3x + c3w / 2

    # ---- Top Unified Token Bus (y=94..130) --------------------------------
    bus_x, bus_y, bus_w, bus_h = 200, 94, 600, 36
    _box(
        s, bus_x, bus_y, bus_w, bus_h,
        "Token x_{t}  \u00b7  Context Window (x_{t\u22122}, x_{t\u22121}, x_{t})  \u00b7  Hidden State h_{t}",
        fill_key="endpoint", stroke_key="endpoint_stroke", title_key="on_endpoint",
        size=12.0, rx=6, sw=1.2, pad=10,
    )
    # Distribution lines to the 3 orthogonal memory columns
    dist_y = 142
    s.path([(cx2, bus_y + bus_h), (cx2, dist_y)], line, sw=1.5)
    s.path([(cx1, dist_y), (cx3, dist_y)], line, sw=1.5)
    _dot(s, cx2, dist_y, line, r=2.6)
    _arrow(s, [(cx1, dist_y), (cx1, 154)], amber, size=6.0, sw=1.6)
    _arrow(s, [(cx2, dist_y), (cx2, 154)], green, size=6.0, sw=1.6)
    _arrow(s, [(cx3, dist_y), (cx3, 154)], blue, size=6.0, sw=1.6)

    # =======================================================================
    # COLUMN 1: Static Lexical Memory (SkipHashEngram)
    # =======================================================================
    col_y, col_h = 154, 424
    _panel(s, c1x, col_y, c1w, col_h, "1. Static Lexical Memory")
    _badge(s, c1x + c1w - 12, col_y + 19, "L1 & L10", c["amber_fill"], amber, stroke=amber, size=11.0)
    s.text(c1x + 14, col_y + 42, "SkipHashEngram \u00b7 zero attention cost",
           11.0, c["ink2"], 500, max_w=c1w - 28)

    # Step 1A: 3-token input window
    m1x, m1w = c1x + 12, c1w - 24
    s.rect(m1x, 206, m1w, 50, c["card"], amber, sw=1.3, rx=5)
    s.text(cx1, 222, "Local Token Window (BOS-masked)", 11.5, amber, 700, anchor="middle", max_w=m1w - 14)
    tok_w, tok_h, tok_g = 76, 22, 10
    tok_x0 = cx1 - (3 * tok_w + 2 * tok_g) / 2
    for i, tlbl in enumerate(("x_{t\u22122}", "x_{t\u22121}", "x_{t}")):
        tx = tok_x0 + i * (tok_w + tok_g)
        s.rect(tx, 229, tok_w, tok_h, c["amber_fill"], amber, sw=1.0, rx=4)
        s.text(tx + tok_w / 2, 244, tlbl, 11.5, c["ink"], 700, anchor="middle")

    _arrow(s, [(cx1, 256), (cx1, 266)], amber, size=6.0, sw=1.5)

    # Step 1B: 8 Deterministic Hash Heads (visual 3-group breakdown)
    s.rect(m1x, 266, m1w, 80, c["amber_fill"], amber, sw=1.5, rx=5)
    s.text(cx1, 283, "8 Deterministic Hash Heads", 12.0, amber, 700, anchor="middle", max_w=m1w - 14)
    h_w, h_h, h_g = 80, 32, 6
    hx0 = cx1 - (3 * h_w + 2 * h_g) / 2
    for i, (ht, hs) in enumerate((
        ("3\u00d7 Bigram", "(t\u22121, t)"),
        ("3\u00d7 Trigram", "(t\u22122..t)"),
        ("2\u00d7 Skip-2", "(t\u22122, t)"),
    )):
        hx = hx0 + i * (h_w + h_g)
        s.rect(hx, 290, h_w, h_h, c["card"], amber, sw=1.0, rx=4)
        s.text(hx + h_w / 2, 304, ht, 11.0, c["ink"], 700, anchor="middle", max_w=h_w - 6)
        s.text(hx + h_w / 2, 318, hs, 11.0, c["ink3"], 400, anchor="middle", max_w=h_w - 6)
    s.text(cx1, 337, "Independent prime salts \u00b7 0 matrix multiply",
           11.0, c["ink2"], 400, anchor="middle", max_w=m1w - 10)

    _arrow(s, [(cx1, 346), (cx1, 358)], amber, size=6.0, sw=1.5)

    # Step 1C: O(1) Embedding Table Lookup
    _box(
        s, m1x, 358, m1w, 66,
        "O(1) Embedding Table Lookup",
        ("8 \u00d7 16-d slices \u2192 concat 128-d vector", "ink", 600),
        ("510M: 262K/head \u00b7 103M: 65.5K/head", "ink2"),
        fill_key="card", stroke_key="amber", title_key="amber", size=12.0, sub_size=11.0,
        rx=5, sw=1.4, pad=6, gap_extra=4.2,
    )

    _arrow(s, [(cx1, 424), (cx1, 436)], amber, size=6.0, sw=1.5)

    # Step 1D: Gated Residual Write (aligned bottom at y=498 across all 3 cols)
    _box(
        s, m1x, 436, m1w, 62,
        "Gated Residual Write (L1, L10)",
        ("h \u2190 h + \u03c3(W_{g}[h; m]) \u00b7 W_{out} m", "ink", 600),
        ("Injected directly into trunk streams", "ink2"),
        fill_key="amber_fill", stroke_key="amber", title_key="amber", size=12.0, sub_size=11.0,
        rx=5, sw=1.4, pad=6, gap_extra=4.0,
    )

    # Role summary box inside Col 1 (aligned y=508..568 across all 3 cols)
    s.rect(m1x, 508, m1w, 60, c["card"], c["hair"], sw=1.2, rx=5)
    s.rect(m1x, 515, 4, 46, amber, rx=2)
    s.text(m1x + 14, 526, "Why Static Engram Matters", 11.5, amber, 700, max_w=m1w - 22)
    s.text(m1x + 14, 543, "Absorbs idioms, syntax & frequent phrases", 11.0, c["ink2"], 500, max_w=m1w - 22)
    s.text(m1x + 14, 559, "so sparse MoE experts focus on reasoning", 11.0, c["ink2"], 500, max_w=m1w - 22)

    # =======================================================================
    # COLUMN 2: Parametric Semantic Memory (SharedSemBank)
    # =======================================================================
    _panel(s, c2x, col_y, c2w, col_h, "2. Parametric Semantic")
    _badge(s, c2x + c2w - 12, col_y + 19, "Shared", c["green_fill"], green, stroke=green, size=11.0)
    s.text(c2x + 14, col_y + 42, "510M: L3, L7, L10 \u00b7 103M: L3, L6, L9",
           11.0, c["ink2"], 500, max_w=c2w - 28)

    m2x, m2w = c2x + 12, c2w - 24
    # Step 2A: Query Projection & Split
    _box(
        s, m2x, 206, m2w, 46,
        "Hidden Query q_{t} = RMSNorm(h_{t})",
        ("4 heads \u00d7 2 unit-norm sub-queries (d_{k}=32)", "ink2"),
        fill_key="card", stroke_key="green", title_key="green", size=12.0, sub_size=11.0,
        rx=5, sw=1.4, pad=6, gap_extra=3.6,
    )

    # Fork to K1 & K2 subkey tables
    k_w, k_h = 114, 54
    k1x, k2x = m2x, m2x + m2w - k_w
    k1_cx, k2_cx = k1x + k_w / 2, k2x + k_w / 2
    s.path([(cx2, 252), (cx2, 259)], green, sw=1.5)
    s.path([(k1_cx, 259), (k2_cx, 259)], green, sw=1.5)
    _arrow(s, [(k1_cx, 259), (k1_cx, 268)], green, size=5.5, sw=1.5)
    _arrow(s, [(k2_cx, 259), (k2_cx, 268)], green, size=5.5, sw=1.5)

    # Step 2B: K1 (left) [XOR badge] K2 (right)
    _box(
        s, k1x, 268, k_w, k_h,
        "Subkey K1",
        ("64 / 128 keys", "ink", 600),
        ("cos(q_{a}, K1)\u00b7\u03c4", "ink2"),
        fill_key="green_fill", stroke_key="green", title_key="green", size=11.5, sub_size=11.0,
        rx=5, sw=1.3, pad=4, gap_extra=3.2,
    )
    _box(
        s, k2x, 268, k_w, k_h,
        "Subkey K2",
        ("64 / 128 keys", "ink", 600),
        ("cos(q_{b}, K2)\u00b7\u03c4", "ink2"),
        fill_key="green_fill", stroke_key="green", title_key="green", size=11.5, sub_size=11.0,
        rx=5, sw=1.3, pad=4, gap_extra=3.2,
    )
    # Center XOR connector pill between K1 and K2
    _pill_center(s, cx2, 293, "\u2295", c["card"], green, stroke=green, size=13.0, h=24, pad_x=7)
    s.text(cx2, 318, "i \u2295 j", 11.0, green, 700, anchor="middle")

    # Converge down into LatinXOR Product-Key Lookup
    s.path([(k1_cx, 322), (k1_cx, 330), (k2_cx, 330), (k2_cx, 322)], green, sw=1.4)
    _arrow(s, [(cx2, 330), (cx2, 340)], green, size=6.0, sw=1.5)

    # Step 2C: Cartesian LatinXOR Product-Key Addressing + Top-8 -> Top-4
    _box(
        s, m2x, 340, m2w, 92,
        "Cartesian LatinXOR Product Keys",
        ("103M: 64\u00d764 = 4,096 slots (2\u00d764 cost)", "ink", 600),
        ("510M: 128\u00d7128 = 16,384 slots (2\u00d7128)", "ink2"),
        ("Top-8 additive pairs \u2192 XOR rerank U[i\u2295j]", "green", 600),
        ("Top-4 softmax weighted value read", "ink2"),
        fill_key="card", stroke_key="green", title_key="green", size=12.0, sub_size=11.0,
        rx=5, sw=1.5, pad=6, gap_extra=4.0,
    )

    _arrow(s, [(cx2, 432), (cx2, 442)], green, size=6.0, sw=1.5)

    # Step 2D: Gated Residual Write (aligned bottom at y=498 across all 3 cols)
    _box(
        s, m2x, 442, m2w, 56,
        "RMSNorm Read + Gated Write",
        ("h \u2190 h + \u03c3(W_{g}[z; r]) \u00b7 W_{out} r", "ink", 600),
        ("EMA load bias used for selection only", "ink2"),
        fill_key="card", stroke_key="green", title_key="green", size=12.0, sub_size=11.0,
        rx=5, sw=1.4, pad=6, gap_extra=3.6,
    )

    # Kora v3.0 Adaptive Semantic Reg Cure Badge (aligned y=508..568 across all 3 cols)
    s.rect(m2x, 508, m2w, 60, c["green_fill"], green, sw=1.6, rx=5)
    s.text(m2x + 12, 526, "Cured by Adaptive Semantic Reg", 11.5, green, 700, max_w=204)
    _badge(s, m2x + m2w - 8, 522, "v3.0", c["card"], green, stroke=green, size=11.0)
    s.text(cx2, 545, "22.4/64 \u2192 64/64 peak active keys", 12.0, green, 700,
           anchor="middle", tabular=True, max_w=m2w - 16)
    s.text(cx2, 561, "Subspace collapse eliminated (0 infer cost)", 11.0, c["ink2"], 400,
           anchor="middle", max_w=m2w - 16)

    # =======================================================================
    # COLUMN 3: Dynamic Context Copy Memory (DualCopyDoc)
    # =======================================================================
    _panel(s, c3x, col_y, c3w, col_h, "3. Dynamic Context Copy")
    _badge(s, c3x + c3w - 12, col_y + 19, "Output", c["blue_fill"], blue, stroke=blue, size=11.0)
    s.text(c3x + 14, col_y + 42, "DualCopyDoc \u00b7 Pointer-Generator",
           11.0, c["ink2"], 500, max_w=c3w - 28)

    m3x, m3w = c3x + 12, c3w - 24
    # Step 3A: Same-document history mask
    _box(
        s, m3x, 206, m3w, 46,
        "Same-Document Prior Tokens",
        ("Reset at <|bos|> \u00b7 0.0 cross-doc leak", "ink2"),
        fill_key="card", stroke_key="blue", title_key="blue", size=12.0, sub_size=11.0,
        rx=5, sw=1.4, pad=6, gap_extra=3.6,
    )

    # Fork into 2 Witness Heads
    wh_w, wh_h, wh_g = 130, 74, 10
    w0x, w1x = m3x, m3x + wh_w + wh_g
    w0_cx, w1_cx = w0x + wh_w / 2, w1x + wh_w / 2
    s.path([(cx3, 252), (cx3, 259)], blue, sw=1.5)
    s.path([(w0_cx, 259), (w1_cx, 259)], blue, sw=1.5)
    _arrow(s, [(w0_cx, 259), (w0_cx, 268)], blue, size=5.5, sw=1.5)
    _arrow(s, [(w1_cx, 259), (w1_cx, 268)], blue, size=5.5, sw=1.5)

    # Step 3B: Two Witness Heads
    _box(
        s, w0x, 268, wh_w, wh_h,
        "Witness Head 0",
        ("Verbatim / Lexical", "blue", 600),
        ("32-d QK + match1/2", "ink2"),
        ("+ diagonal witness", "ink2"),
        fill_key="blue_fill", stroke_key="blue", title_key="blue", size=11.5, sub_size=11.0,
        rx=5, sw=1.3, pad=4, gap_extra=3.8,
    )
    _box(
        s, w1x, 268, wh_w, wh_h,
        "Witness Head 1",
        ("Context / Semantic", "blue", 600),
        ("32-d QK + recency", "ink2"),
        ("+ diagonal witness", "ink2"),
        fill_key="blue_fill", stroke_key="blue", title_key="blue", size=11.5, sub_size=11.0,
        rx=5, sw=1.3, pad=4, gap_extra=3.8,
    )

    # Converge down into P_copy(y_t)
    s.path([(w0_cx, 342), (w0_cx, 350), (w1_cx, 350), (w1_cx, 342)], blue, sw=1.4)
    _arrow(s, [(cx3, 350), (cx3, 358)], blue, size=6.0, sw=1.5)

    # Step 3C: Copy Distribution P_copy(y_t)
    _box(
        s, m3x, 358, m3w, 66,
        "Copy Distribution P_{copy}(y_{t})",
        ("Adaptive head blend \u03b1 = \u03c0_{0}\u03b1_{0} + \u03c0_{1}\u03b1_{1}", "ink", 600),
        ("Scatters mass onto prior doc token IDs", "ink2"),
        fill_key="card", stroke_key="blue", title_key="blue", size=12.0, sub_size=11.0,
        rx=5, sw=1.5, pad=6, gap_extra=4.2,
    )

    _arrow(s, [(cx3, 424), (cx3, 434)], blue, size=6.0, sw=1.5)

    # Step 3D: Detached ConfidenceGuard Gate (aligned bottom at y=498 across all 3 cols)
    _box(
        s, m3x, 434, m3w, 64,
        "Detached ConfidenceGuard",
        ("Gate \u03bb_{t} \u2208 [0, 1] \u00b7 stop-grad log P_{max}", "amber", 700),
        ("Scales down copying when base LM", "ink2"),
        ("is already confident on next token", "ink2"),
        fill_key="amber_fill", stroke_key="amber", title_key="amber", size=12.0, sub_size=11.0,
        rx=5, sw=1.5, pad=6, gap_extra=3.2,
    )

    # Zero-leak + Flash summary box inside Col 3 (aligned y=508..568 across all 3 cols)
    s.rect(m3x, 508, m3w, 60, c["blue_fill"], blue, sw=1.2, rx=5)
    s.text(cx3, 533, "Verbatim Recall for Names, Code & IDs", 11.5, blue, 700,
           anchor="middle", max_w=m3w - 14)
    s.text(cx3, 553, "FlashDualCopyDoc: 7.93\u00d7 speed \u00b7 20.84\u00d7 VRAM", 11.0, c["ink2"], 500,
           anchor="middle", tabular=True, max_w=m3w - 14)

    # =======================================================================
    # CONNECTORS: Columns 1-3 -> Bottom Synthesis Bar
    # =======================================================================
    lm_x, lm_y, lm_w, lm_h = 40, 612, 264, 76
    lm_cx = lm_x + lm_w / 2
    rail_y = 596

    s.path([(cx1, col_y + col_h), (cx1, rail_y)], amber, sw=1.6)
    s.path([(cx2, col_y + col_h), (cx2, rail_y)], green, sw=1.6)
    s.path([(lm_cx, rail_y), (cx2, rail_y)], green, sw=1.6)
    _dot(s, cx1, rail_y, amber, r=2.8)
    _arrow(s, [(lm_cx, rail_y), (lm_cx, lm_y)], line, size=6.5, sw=1.6)
    s.text((cx1 + cx2) / 2, rail_y - 9, "Enrich residual h_{t} inside trunk",
           11.0, c["ink2"], 600, anchor="middle", max_w=240)

    eq_x, eq_y, eq_w, eq_h = 356, 612, 604, 76
    _arrow(s, [(cx3, col_y + col_h), (cx3, eq_y)], blue, size=6.5, sw=1.6)
    s.text(cx3 - 10, 599, "P_{copy}(y_{t}) & \u03bb_{t}", 11.0, blue, 700, anchor="end")

    # =======================================================================
    # BOTTOM SYNTHESIS BAR: Trunk LM Head + Unified Mixture Equation
    # =======================================================================
    _box(
        s, lm_x, lm_y, lm_w, lm_h,
        "Trunk \u2192 Tied LM Head",
        ("Final RMSNorm + Tied Embedding", "ink2"),
        ("Base probability  P_{vocab}(y_{t})", "blue", 700),
        fill_key="card", stroke_key="blue", title_key="blue", size=12.5, sub_size=11.0,
        rx=6, sw=1.5, pad=8, gap_extra=4.4,
    )
    _arrow(s, [(lm_x + lm_w, lm_y + lm_h / 2), (eq_x, lm_y + lm_h / 2)], line, size=6.5, sw=1.6)
    s.text((lm_x + lm_w + eq_x) / 2, lm_y + lm_h / 2 - 9, "P_{vocab}", 11.0, c["ink2"], 600, anchor="middle")

    # Charcoal Hero Equation Banner
    s.rect(eq_x, eq_y, eq_w, eq_h, c["endpoint"], c["endpoint_stroke"], sw=1.3, rx=6)
    s.text(eq_x + eq_w / 2, eq_y + 20, "UNIFIED NEXT-TOKEN PROBABILITY MIXTURE",
           11.0, c["on_endpoint2"], 600, anchor="middle", max_w=eq_w - 24)
    s.text(
        eq_x + eq_w / 2, eq_y + 46,
        "P(y_{t} | x_{\u2264t}) = (1 \u2212 \u03bb_{t}) \u00b7 P_{vocab}(y_{t}) + \u03bb_{t} \u00b7 P_{copy}(y_{t})",
        16.5, c["on_endpoint"], 700, anchor="middle", max_w=eq_w - 24,
    )
    s.text(
        eq_x + eq_w / 2, eq_y + 66,
        "Smooth, calibrated blend \u2014 collapses cleanly to P_{vocab} when \u03bb_{t} \u2192 0 or at document start",
        11.0, c["on_endpoint2"], 400, anchor="middle", max_w=eq_w - 24,
    )

    # =======================================================================
    # 3-PILL CONTRAST FOOTER (aligned cleanly under Columns 1, 2, 3)
    # =======================================================================
    py, ph = 702, 64
    pills = (
        (c1x, c1w, amber, "O(1) Static N-grams", "Timescale: Corpus-static", "Cost: 8 hash lookups \u00b7 Idioms & syntax"),
        (c2x, c2w, green, "O(128) Shared Concept Bank", "Timescale: Parametric", "Cost: 2\u00d7N subkeys \u00b7 Cross-layer semantics"),
        (c3x, c3w, blue, "O(T) Exact In-Context Recall", "Timescale: Document-local", "Cost: 2\u00d732 Witness \u00b7 Verbatim copying"),
    )
    for px, pw, acc, head, line1, line2 in pills:
        s.rect(px, py, pw, ph, c["card"], c["hair"], sw=1.2, rx=6)
        s.rect(px, py + 8, 4, ph - 16, acc, rx=2)
        s.text(px + 14, py + 21, head, 12.0, acc, 700, max_w=pw - 22)
        s.text(px + 14, py + 39, line1, 11.0, c["ink"], 600, max_w=pw - 22)
        s.text(px + 14, py + 55, line2, 11.0, c["ink2"], 400, max_w=pw - 22)

    return s.render()


FIGURES = {
    "kora_v30_decoder_block": build_v30_decoder_block,
    "kora_tri_memory_mechanics": build_tri_memory_mechanics,
}


# ---------------------------------------------------------------------------
# Strict programmatic QA verifier (XML, WCAG >= 4.5:1, overlap, clipping, lint)
# ---------------------------------------------------------------------------


def _contrast_ratio(fg: str, bg: str) -> float:
    def _lum(hx: str) -> float:
        rgb = [int(hx[j:j + 2], 16) / 255.0 for j in (1, 3, 5)]
        ch = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]
    a, b = _lum(fg), _lum(bg)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def verify_svg_source(name: str, theme: str, source: str) -> tuple[list[str], float]:
    """Validate XML, accessibility, WCAG >= 4.5:1, zero overlap, zero clipping, and clean copy."""
    root = ET.fromstring(source)
    w_svg = float(root.get("width"))
    h_svg = float(root.get("height"))
    ids = {e.attrib["id"] for e in root.iter() if "id" in e.attrib}
    if root.get("role") != "img" or not set(root.attrib.get("aria-labelledby", "").split()) <= ids:
        raise ValueError(f"{name}_{theme}: missing role='img' or aria-labelledby target")

    desc_el = root.find("{http://www.w3.org/2000/svg}desc")
    if desc_el is None or len((desc_el.text or "").strip()) < 80:
        raise ValueError(f"{name}_{theme}: missing rich <desc> alt text")

    # Forbidden text checks (Cyrillic, Windows drive paths, internal flag codes d1..d5, e1..e5, v1..v5, j3)
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag in ("title", "desc", "text"):
            blob = "".join(el.itertext())
            if re.search(r"[\u0400-\u04ff]", blob):
                raise ValueError(f"{name}_{theme}: Cyrillic disallowed in {blob!r}")
            if re.search(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]", blob):
                raise ValueError(f"{name}_{theme}: Windows drive path disallowed in {blob!r}")
            if re.search(r"(?<![A-Za-z0-9_.])(?:[edv][1-5]|j3)(?![A-Za-z0-9_.])", blob, re.I):
                raise ValueError(f"{name}_{theme}: internal flag code disallowed in {blob!r}")

    surfaces: list[tuple[float, float, float, float, str]] = []
    labels: list[str] = []
    ratios: list[float] = []
    boxes: list[tuple[float, float, float, float, str]] = []

    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "rect" and el.get("fill", "").startswith("#"):
            rx = float(el.get("x", 0))
            ry = float(el.get("y", 0))
            rw = float(el.get("width"))
            rh = float(el.get("height"))
            surfaces.append((rx, ry, rx + rw, ry + rh, el.get("fill")))
        if tag != "text":
            continue
        txt = "".join(el.itertext())
        sz = float(el.get("font-size"))
        wt = int(el.get("font-weight", 400))
        x = float(el.get("x"))
        y = float(el.get("y"))
        anc = el.get("text-anchor", "start")
        tw = _text_width(txt, sz, wt)
        x0 = x - tw if anc == "end" else (x - tw / 2 if anc == "middle" else x)
        x1 = x0 + tw
        y0, y1 = y - 0.78 * sz, y + 0.22 * sz

        if x0 < 0 or x1 > w_svg or y0 < 0 or y1 > h_svg:
            raise ValueError(f"{name}_{theme}: text out of canvas bounds: {txt!r}")

        ymid = y - 0.35 * sz
        cover = next(
            ((sx0, sy0, sx1, sy1, shade) for sx0, sy0, sx1, sy1, shade in reversed(surfaces)
             if sx0 <= x <= sx1 and sy0 <= ymid <= sy1),
            None,
        )
        if cover is None:
            raise ValueError(f"{name}_{theme}: no covering surface for {txt!r}")
        sx0, sy0, sx1, sy1, shade = cover
        ratio = _contrast_ratio(el.get("fill"), shade)
        if ratio < 4.5 or sz < 11.0:
            raise ValueError(f"{name}_{theme}: {txt!r} {sz}px contrast {ratio:.3f}:1 on {shade}")
        if (sx1 - sx0) < (w_svg - 80):
            if x0 < sx0 - 1.0 or x1 > sx1 + 1.0 or y0 < sy0 - 1.5 or y1 > sy1 + 1.5:
                raise ValueError(
                    f"{name}_{theme}: text clipped outside card [{sx0:.1f}..{sx1:.1f}, {sy0:.1f}..{sy1:.1f}]: "
                    f"{txt!r} box [{x0:.1f}..{x1:.1f}, {y0:.1f}..{y1:.1f}]"
                )

        labels.append(txt)
        ratios.append(ratio)
        boxes.append((x0, y0, x1, y1, txt))

    for i, (ax0, ay0, ax1, ay1, atxt) in enumerate(boxes):
        for bx0, by0, bx1, by1, btxt in boxes[i + 1:]:
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                raise ValueError(f"{name}_{theme}: text overlap {atxt!r} vs {btxt!r}")

    return labels, min(ratios)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build and verify Kora v3.0 core mechanism SVGs.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write all 4 SVGs after verification")
    mode.add_argument("--verify", action="store_true", help="verify generated SVGs without writing")
    args = parser.parse_args(argv)
    if not args.write and not args.verify:
        args.write = True

    Svg = _resolve_svg_cls(None)
    outputs: dict[str, bytes] = {}
    for name, builder in FIGURES.items():
        first_labels = None
        for theme in ("light", "dark"):
            svg_src = builder(theme, Svg)
            labels, min_cr = verify_svg_source(name, theme, svg_src)
            if first_labels is not None and labels != first_labels:
                raise ValueError(f"{name}: light/dark label parity mismatch")
            first_labels = labels
            outputs[f"{name}_{theme}.svg"] = svg_src.encode("utf-8")
            print(f"OK {name}_{theme}.svg: {len(labels)} labels, min contrast {min_cr:.3f}:1")

    if args.write:
        for fname, payload in outputs.items():
            (OUT / fname).write_bytes(payload)
        print(f"Wrote {len(outputs)} SVGs to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
