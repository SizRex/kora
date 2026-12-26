#!/usr/bin/env python3
"""Render systems & decoder mechanism SVGs for Kora v3.0-E and kora-rs-v27.

Exports:
    build_v30_training_dynamics(theme, svg_cls=None) -> str
    build_kora_rs_decoder_speculative(theme, svg_cls=None) -> str

Matches the exact cool-gray stage, card hierarchy, hairline strokes, palette,
typography, and >= 4.5:1 WCAG contrast system of ``render_diagrams.py``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

OUT = Path(__file__).resolve().parent
MINUS = "\u2212"

THEMES = {
    "light": {
        "canvas": "#ffffff",
        "stage": "#f7f9fc",
        "panel": "#e9eef4",
        "band": "#dbe3eb",
        "card": "#ffffff",
        "ink": "#17212b",
        "ink2": "#3b4855",
        "ink3": "#5c6b7a",
        "line": "#29343f",
        "neutral": "#8a97a5",
        "hair": "#e4e9ef",
        "axis": "#aeb8c3",
        "blue": "#1d74c6",
        "blue_fill": "#edf4fc",
        "green": "#13865b",
        "green_fill": "#e9f6f0",
        "amber": "#b45309",
        "amber_fill": "#fef3c7",
        "red": "#c8323c",
        "red_fill": "#fdecef",
        "endpoint": "#212b34",
        "endpoint_stroke": "#212b34",
        "on_endpoint": "#ffffff",
        "on_endpoint2": "#b9c4ce",
    },
    "dark": {
        "canvas": "#0d1117",
        "stage": "#10161e",
        "panel": "#161c26",
        "band": "#1d2531",
        "card": "#0f141b",
        "ink": "#e6edf3",
        "ink2": "#b6c0ca",
        "ink3": "#8b98a6",
        "line": "#8e9bab",
        "neutral": "#5d6a79",
        "hair": "#1f2731",
        "axis": "#3b4654",
        "blue": "#58a6ff",
        "blue_fill": "#0f2238",
        "green": "#3fb978",
        "green_fill": "#0f211b",
        "amber": "#f0a73a",
        "amber_fill": "#2a1f0d",
        "red": "#f47067",
        "red_fill": "#2d1418",
        "endpoint": "#29323f",
        "endpoint_stroke": "#3c4757",
        "on_endpoint": "#f0f6fc",
        "on_endpoint2": "#a9b5c1",
    },
}

_GLYPHS = (
    ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~'
    '\u2013\u2014\u2212\xd7\xb7\u2192\u2190\u2191\u2193\u03bb\xb2\xb3\u2295\u2264\u2265\u2016\u2082'
    '\u2026\u2019\u0394\u221a\u2211\u2248\xb1\u03b3\u03c3\u03a3'
)
_W_REG = [
    278, 284, 392, 591, 556, 889, 800, 230, 333, 333, 417, 684, 278, 400, 278, 390,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 684, 684, 684, 556,
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 898, 748, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 302, 379, 302, 684, 556,
    333, 556, 588, 500, 589, 556, 313, 589, 566, 242, 242, 500, 242, 861, 566, 586,
    588, 589, 348, 500, 339, 566, 500, 723, 500, 500, 500, 334, 260, 334, 684, 556,
    1000, 684, 684, 333, 1000, 1000, 500, 500, 500, 366, 366, 750, 685, 685, 459, 750,
    1000, 229, 668, 650, 713, 685, 684, 560, 600, 650,
]
_W_BOLD = [
    278, 333, 493, 592, 575, 889, 850, 293, 369, 369, 455, 707, 278, 404, 278, 443,
    575, 575, 575, 575, 576, 575, 575, 575, 575, 575, 333, 333, 707, 707, 707, 611,
    975, 722, 722, 722, 737, 667, 611, 778, 766, 317, 556, 722, 611, 957, 790, 778,
    667, 778, 722, 667, 611, 723, 667, 1005, 667, 667, 611, 369, 436, 369, 707, 556,
    333, 556, 620, 556, 619, 556, 383, 619, 611, 284, 284, 559, 284, 916, 611, 611,
    620, 619, 398, 556, 389, 611, 556, 797, 556, 556, 500, 389, 326, 389, 707, 556,
    1000, 707, 707, 333, 1000, 1000, 500, 500, 556, 404, 404, 750, 708, 708, 596, 750,
    1000, 290, 719, 650, 713, 708, 707, 600, 640, 690,
]
_REG = dict(zip(_GLYPHS, _W_REG))
_BOLD = dict(zip(_GLYPHS, _W_BOLD))
_RICH = re.compile(r"([_^])\{([^}]*)\}")
_COMBINING_HAT = "\u0302"


def _text_width(s: str, size: float, weight: int = 400) -> float:
    table = _BOLD if weight >= 600 else _REG
    total = 0.0
    pos = 0
    runs = []
    for m in _RICH.finditer(s):
        if m.start() > pos:
            runs.append((s[pos:m.start()], ""))
        runs.append((m.group(2), m.group(1)))
        pos = m.end()
    if pos < len(s):
        runs.append((s[pos:], ""))
    for chunk, kind in runs:
        scale = 0.80 if kind else 1.0
        for ch in chunk:
            if ch == _COMBINING_HAT:
                continue
            total += table.get(ch, 640) * size * scale / 1000.0
    return total * 1.04


def _resolve_svg_cls(svg_cls):
    if svg_cls is not None:
        return svg_cls
    from render_diagrams import Svg  # lazy import avoids circular dependency
    return Svg


def _stage(s, x, y, w, h) -> None:
    s.rect(x, y, w, h, s.c["stage"], rx=8)


def _panel(s, x, y, w, h, title=None, meta=None) -> None:
    s.rect(x, y, w, h, s.c["panel"], rx=5)
    meta_w = 0.0
    if meta:
        meta_w = s.text(x + w - 16, y + 24, meta, 11.5, s.c["ink3"], 500, anchor="end", tabular=True)
    if title:
        s.text(x + 16, y + 24, title, 14.0, s.c["ink"], 600, max_w=w - 48 - meta_w)


def _badge(s, x_right, y_mid, label, fill, ink, stroke=None, size=11.0) -> float:
    w = _text_width(label, size, 700) + 16
    h = 20
    s.rect(x_right - w, y_mid - h / 2, w, h, fill, stroke, sw=1.0 if stroke else 0.0, rx=10)
    s.text(x_right - w / 2, y_mid + 3.8, label, size, ink, 700, anchor="middle")
    return w


def _pill_center(s, cx, y_mid, label, fill, ink, stroke=None, size=11.0) -> float:
    w = _text_width(label, size, 700) + 20
    h = 22
    s.rect(cx - w / 2, y_mid - h / 2, w, h, fill, stroke, sw=1.1 if stroke else 0.0, rx=11)
    s.text(cx, y_mid + 3.8, label, size, ink, 700, anchor="middle")
    return w


def _arrow(s, pts, color=None, size=6.5, sw=1.5, dash=None) -> None:
    s.path(pts, color or s.c["line"], sw=sw, arrow=size, dash=dash)


def _dot(s, x, y, color, r=2.8) -> None:
    s.circle(x, y, r, color)


def _header_legend(s, x_right, y, items) -> None:
    cx = x_right
    for label, col in reversed(items):
        tw = _text_width(label, 12.0, 600)
        s.text(cx, y, label, 12.0, s.c["ink2"], 600, anchor="end")
        s.circle(cx - tw - 9, y - 4, 4.5, col)
        cx -= tw + 28


# ---------------------------------------------------------------------------
# Diagram Pair 3: Kora v3.0-E Zero-Inference-Cost Training Loop
# ---------------------------------------------------------------------------


def build_v30_training_dynamics(theme: str, svg_cls=None) -> str:
    """Build Diagram Pair 3: Kora v3.0-E training loop & export boundary."""
    Svg = _resolve_svg_cls(svg_cls)
    W, H = 1000, 760
    title = "How Kora v3.0-E Achieves Gains at Zero Inference Cost"
    desc = (
        "Two-zone systems diagram showing how Kora v3.0-E improves quality at zero inference cost. "
        "On the left, four interacting training-time controllers — Adaptive Semantic Regularizer with "
        "5% delay, 5-15% sin-squared ramp, softplus hinge ECF and EMA reader weighting [0.20, 1.50]; "
        "4-Bucket Spike-Only Clipping plus Pointer Head-Muon (2, 32, d); Hash-Collision Guard plus "
        "BOS-Safe Vocab Centering; and Per-Head Q/KV Orthogonalization, soft 0.50 mHC2 stream ceiling, "
        "and scale-safe 3% [128, 4096] Tri-SWA — form a super-additive loop (-0.00344 BPB net synergy, "
        "2.97x tighter seed spread) that trains the Sparse MoE Decoder while curing SharedSemBank "
        "key collapse (22.4 to 63.8 of 64), lifting L9 gate 3.4x, cutting hash norm noise ~10x, "
        "clearing L10 ceiling saturation (100% to 0%), and eliminating late-tail erosion (0.0000). "
        "Across the vertical Export Boundary, all four controllers are discarded, leaving an identical "
        "KORA2 inference model (510.4M / 160.1M active prod or 103.8M / 56.6M active pilot) with +0 "
        "parameters, +0 FLOPs/token, +0 B KV cache, drop-in kora-rs-v27 compatibility (4,248 tok/s "
        "Q4_0 B1, 64/64 parity), and 2-seed verified gains of -0.00352 BPB Mix, -0.0081 Wiki OOD, and "
        "+0.65 pp LAMBADA."
    )
    s = Svg("v30train", W, H, theme, title, desc)
    c = s.c
    blue, green, amber, line = c["blue"], c["green"], c["amber"], c["line"]
    surface = c["card"]

    # Header
    s.text(32, 42, title, 22.0, c["ink"], 700, max_w=W - 64)
    s.text(
        32,
        66,
        "Four interacting training-time controllers cure representation collapse and late-tail erosion "
        "\u2014 then drop away cleanly at export",
        13.0,
        c["ink2"],
        max_w=W - 64,
    )
    _stage(s, 24, 84, W - 48, H - 126)
    s.text(
        32,
        H - 18,
        "Wave 14 256 MiB paired validation (65.83M tokens/seed, seeds 4829 & 9059) \u00b7 "
        "510.4M / 160.1M active & 103.8M / 56.6M active topologies \u00b7 zero inference overhead",
        11.5,
        c["ink3"],
        tabular=True,
        max_w=W - 64,
    )

    # Top zone strip above left/right panels
    exp_x = 684.0
    s.text(44, 109, "TRAINING ONLY \u00b7 4 INTERACTING CONTROLLERS", 11.5, blue, 700, max_w=540)
    _pill_center(s, exp_x, 106, "Export Boundary", c["amber_fill"], amber, stroke=amber, size=11.0)
    s.text(956, 109, "INFERENCE \u00b7 ZERO EXTRA COST", 11.5, green, 700, anchor="end", max_w=205)

    # Vertical dashed Export Boundary dividing Training Only -> Inference
    s.path([(exp_x, 120), (exp_x, 712)], amber, sw=1.8, dash="6 4")

    # ---- Left Zone: Training-Time Optimization Loop (~70% width) ----------
    lp_x, lp_y, lp_w, lp_h = 38, 126, 614, 586
    _panel(s, lp_x, lp_y, lp_w, lp_h, "Training-Time Optimization Loop", "active only in backprop & step")

    col1_x, col2_x, pw = 52, 354, 286
    top_y, ph = 162, 160
    bot_y = 480

    pillars = [
        (
            col1_x,
            top_y,
            "1. Adaptive Semantic Reg.",
            "SemBank",
            green,
            c["green_fill"],
            "5% delay \u2192 5\u201315% sin\u00b2 ramp (\u03bb=0.006)",
            "Softplus hinge ECF (16 slices) + EMA",
            "reader weights [0.20, 1.50] + bias decay",
            "SemBank: 22.4 \u2192 63.8 / 64 (64 peak)",
        ),
        (
            col2_x,
            top_y,
            "2. Spike Clip + Head-Muon",
            "4-Bucket",
            blue,
            c["blue_fill"],
            "Decouples vocab / trunk / ptr / hc_route",
            "Zero-sync spike ceiling + per-head",
            "(2, 32, d) orthogonal copy-value Muon",
            "L9 gate 3.4\u00d7 \u00b7 copy PR 11.5 \u2192 23.5",
        ),
        (
            col1_x,
            bot_y,
            "3. Hash Guard + BOS-Safe",
            "Engram",
            amber,
            c["amber_fill"],
            "Hit-normalized SNR collision decay",
            "per 65K slice on SkipHashEngram",
            "Zero-drift <|bos|> in BalancedNesterov",
            "Cuts hash norm noise ~10\u00d7 (2.59 \u2192 0.25)",
        ),
        (
            col2_x,
            bot_y,
            "4. Q/KV Ortho + Ceiling + SWA",
            "mHC2",
            blue,
            c["blue_fill"],
            "Per-head Q & K/V polar5 ortho splits",
            "Soft 0.50 row-norm guard on mHC2",
            "Scale-safe 3% [128, 4096] Tri-SWA",
            "L10 sat. 100% \u2192 0% \u00b7 erosion 0.0000",
        ),
    ]

    for px, py, ptitle, pbadge, pcol, pfill, l1, l2, l3, outcome in pillars:
        s.rect(px, py, pw, ph, surface, pcol, sw=1.5, rx=6)
        bw = _badge(s, px + pw - 10, py + 21, pbadge, pfill, pcol, stroke=pcol, size=11.0)
        s.text(px + 12, py + 25, ptitle, 12.0, pcol, 700, max_w=pw - bw - 26)
        s.path([(px + 12, py + 38), (px + pw - 12, py + 38)], c["hair"], sw=1.0)
        s.text(px + 12, py + 57, l1, 11.5, c["ink"], 600, max_w=pw - 24)
        s.text(px + 12, py + 76, l2, 11.5, c["ink2"], max_w=pw - 24)
        s.text(px + 12, py + 95, l3, 11.5, c["ink2"], max_w=pw - 24)
        # Bottom green outcome pill inside each pillar
        s.rect(px + 10, py + 114, pw - 20, 34, c["green_fill"], green, sw=1.1, rx=5)
        s.text(px + pw / 2, py + 135, outcome, 11.5, green, 700, anchor="middle", tabular=True, max_w=pw - 30)

    # Thin horizontal synergy arrows between Top pair (1 <-> 2) and Bottom pair (3 <-> 4)
    gx_l, gx_r = col1_x + pw, col2_x
    for ym in (top_y + 78, bot_y + 78):
        _arrow(s, [(gx_l, ym - 4), (gx_r, ym - 4)], green, size=5.5, sw=1.3)
        _arrow(s, [(gx_r, ym + 4), (gx_l, ym + 4)], green, size=5.5, sw=1.3)

    # Vertical thin synergy connectors along outer left/middle gutter? No: clean connectors into Central Hub!
    hub_x, hub_y, hub_w, hub_h = 52, 356, 346, 92
    dec_x, dec_y, dec_w, dec_h = 420, 356, 220, 92

    # Central Super-Additive Loop card
    s.rect(hub_x, hub_y, hub_w, hub_h, c["green_fill"], green, sw=1.8, rx=6)
    s.text(hub_x + hub_w / 2, hub_y + 24, "Super-Additive Loop", 14.0, green, 700, anchor="middle", max_w=hub_w - 24)
    s.text(
        hub_x + hub_w / 2,
        hub_y + 46,
        f"{MINUS}0.00344 BPB net synergy \u00b7 2.97\u00d7 tighter seed spread",
        11.5,
        c["ink"],
        700,
        anchor="middle",
        tabular=True,
        max_w=hub_w - 20,
    )
    s.text(
        hub_x + hub_w / 2,
        hub_y + 67,
        f"Solo arms lose (+0.00280) \u2192 stack wins ({MINUS}0.00064)",
        11.0,
        c["ink2"],
        anchor="middle",
        tabular=True,
        max_w=hub_w - 20,
    )

    # Sparse MoE Decoder target card (trained by the loop, exported across boundary)
    s.rect(dec_x, dec_y, dec_w, dec_h, surface, blue, sw=1.7, rx=6)
    s.text(dec_x + dec_w / 2, dec_y + 24, "Sparse MoE Decoder", 13.5, blue, 700, anchor="middle", max_w=dec_w - 20)
    s.text(dec_x + dec_w / 2, dec_y + 47, "12L / 14L Trunk + Tri-Memory", 11.5, c["ink"], 600,
           anchor="middle", max_w=dec_w - 20)
    s.text(dec_x + dec_w / 2, dec_y + 67, "DualCopyDoc \u00b7 DepthRoute", 11.0, c["ink2"],
           anchor="middle", max_w=dec_w - 20)

    # Arrows: 4 Pillars -> Super-Additive Loop -> Sparse MoE Decoder
    p1_cx = col1_x + pw / 2
    p2_cx = col2_x + pw / 2
    _arrow(s, [(p1_cx, top_y + ph), (p1_cx, hub_y)], green, size=6.0, sw=1.5)
    _arrow(s, [(p2_cx, top_y + ph), (p2_cx, top_y + ph + 16), (318, top_y + ph + 16), (318, hub_y)],
           blue, size=6.0, sw=1.5)
    _arrow(s, [(p1_cx, bot_y), (p1_cx, hub_y + hub_h)], amber, size=6.0, sw=1.5)
    _arrow(s, [(p2_cx, bot_y), (p2_cx, bot_y - 16), (318, bot_y - 16), (318, hub_y + hub_h)],
           blue, size=6.0, sw=1.5)
    _arrow(s, [(hub_x + hub_w, hub_y + hub_h / 2), (dec_x, dec_y + dec_h / 2)], green, size=6.5, sw=1.7)

    # Direct weight-update arrows from Pillars 2 & 4 right-side into Sparse MoE Decoder (subtle dashed)
    _arrow(s, [(p2_cx + 42, top_y + ph), (p2_cx + 42, dec_y)], blue, size=5.5, sw=1.2, dash="3 2")
    _arrow(s, [(p2_cx + 42, bot_y), (p2_cx + 42, dec_y + dec_h)], blue, size=5.5, sw=1.2, dash="3 2")

    # Bottom Discard Strip (explicitly shows what drops away before export!)
    disc_x, disc_y, disc_w, disc_h = 52, 652, 588, 46
    s.rect(disc_x, disc_y, disc_w, disc_h, c["amber_fill"], amber, sw=1.1, rx=5)
    s.text(
        disc_x + disc_w / 2,
        disc_y + 18,
        "Discarded at Export (All 4 Training-Only Controllers Dropped):",
        11.5,
        amber,
        700,
        anchor="middle",
        max_w=disc_w - 20,
    )
    s.text(
        disc_x + disc_w / 2,
        disc_y + 36,
        "ECF projections \u00b7 EMA readers \u00b7 ZClip-4 stats \u00b7 NorMuon \u00b7 SNR decay \u00b7 mHC guard \u00b7 Tri-SWA",
        11.0,
        c["ink2"],
        anchor="middle",
        max_w=disc_w - 16,
    )

    # ---- Right Zone: Identical Inference Artifact (~28% width) ------------
    rp_x, rp_y, rp_w, rp_h = 716, 126, 246, 586
    _panel(s, rp_x, rp_y, rp_w, rp_h, "Identical Inference Artifact")
    rx, rw = rp_x + 14, rp_w - 28
    rcx = rx + rw / 2

    # Card 1: KORA2 Model (dark endpoint card)
    k_y, k_h = 162, 124
    s.rect(rx, k_y, rw, k_h, c["endpoint"], c["endpoint_stroke"], sw=1.2, rx=6)
    s.text(rcx, k_y + 30, "KORA2 Model", 14.5, c["on_endpoint"], 700, anchor="middle", max_w=rw - 20)
    s.text(rcx, k_y + 55, "510.4M / 160.1M active (prod)", 11.5, c["on_endpoint2"], 600,
           anchor="middle", tabular=True, max_w=rw - 18)
    s.text(rcx, k_y + 76, "103.8M / 56.6M active (pilot)", 11.5, c["on_endpoint2"],
           anchor="middle", tabular=True, max_w=rw - 18)
    s.text(rcx, k_y + 102, "Identical topology to baseline", 11.0, c["on_endpoint"], 600,
           anchor="middle", max_w=rw - 18)

    # Export Arrow crossing the vertical dashed Export Boundary cleanly into KORA2 Model!
    dec_mid_y = dec_y + dec_h / 2
    k_mid_y = k_y + k_h / 2
    _arrow(s, [(dec_x + dec_w, dec_mid_y), (700, dec_mid_y), (700, k_mid_y), (rx, k_mid_y)],
           green, size=7.0, sw=2.0)

    # Card 2: Zero Inference Overhead
    z_y, z_h = 302, 120
    s.rect(rx, z_y, rw, z_h, c["green_fill"], green, sw=1.5, rx=6)
    s.text(rcx, z_y + 24, "Zero Inference Overhead", 13.0, green, 700, anchor="middle", max_w=rw - 18)
    s.text(rcx, z_y + 49, "+0 parameters", 12.0, c["ink"], 700, anchor="middle", tabular=True, max_w=rw - 18)
    s.text(rcx, z_y + 70, "+0 FLOPs / token", 12.0, c["ink"], 700, anchor="middle", tabular=True, max_w=rw - 18)
    s.text(rcx, z_y + 91, "+0 B KV cache", 12.0, c["ink"], 700, anchor="middle", tabular=True, max_w=rw - 18)

    # Card 3: Drop-in kora-rs-v27 Compatible
    r_y, r_h = 438, 114
    s.rect(rx, r_y, rw, r_h, c["blue_fill"], blue, sw=1.4, rx=6)
    s.text(rcx, r_y + 24, "Drop-In kora-rs-v27", 13.0, blue, 700, anchor="middle", max_w=rw - 18)
    s.text(rcx, r_y + 48, "4,248 tok/s Q4_0 B1 (103M)", 11.5, c["ink"], 600,
           anchor="middle", tabular=True, max_w=rw - 18)
    s.text(rcx, r_y + 68, "2,024 tok/s Q4_0 B1 (510M)", 11.5, c["ink2"],
           anchor="middle", tabular=True, max_w=rw - 18)
    s.text(rcx, r_y + 90, "64/64 greedy CPU parity", 11.5, green, 700,
           anchor="middle", tabular=True, max_w=rw - 18)

    # Card 4: Bottom Green 2-Seed Verified Result Summary
    g_y, g_h = 568, 130
    s.rect(rx, g_y, rw, g_h, surface, green, sw=1.8, rx=6)
    s.rect(rx, g_y + 10, 4, g_h - 20, green, rx=2)
    s.text(rx + 14, g_y + 24, "2-Seed Verified Gains", 13.0, green, 700, max_w=rw - 24)
    s.text(rx + 14, g_y + 48, f"{MINUS}0.00352 BPB Mix (p = 1.000)", 11.5, c["ink"], 700,
           tabular=True, max_w=rw - 22)
    s.text(rx + 14, g_y + 69, f"{MINUS}0.0081 Wiki OOD (114/124)", 11.5, green, 700,
           tabular=True, max_w=rw - 22)
    s.text(rx + 14, g_y + 90, "+0.65 pp LAMBADA (p=0.0093)", 11.5, amber, 700,
           tabular=True, max_w=rw - 22)
    s.text(rx + 14, g_y + 112, "0.0000 erosion \u00b7 2.97\u00d7 tighter", 11.0, c["ink2"],
           tabular=True, max_w=rw - 22)

    # Vertical connectors in Right Zone
    _arrow(s, [(rcx, k_y + k_h), (rcx, z_y)], line, size=6.0, sw=1.4)
    _arrow(s, [(rcx, z_y + z_h), (rcx, r_y)], green, size=6.0, sw=1.4)
    _arrow(s, [(rcx, r_y + r_h), (rcx, g_y)], blue, size=6.0, sw=1.4)

    return s.render()


# ---------------------------------------------------------------------------
# Diagram Pair 4: Native Rust CPU Decoder (kora-rs-v27) & KoraFlash Speculation
# ---------------------------------------------------------------------------


def build_kora_rs_decoder_speculative(theme: str, svg_cls=None) -> str:
    """Build Diagram Pair 4: kora-rs-v27 CPU decoder & KoraFlash speculative island."""
    Svg = _resolve_svg_cls(svg_cls)
    W, H = 1000, 780
    title = "Native Rust CPU Decoder (kora-rs-v27) & KoraFlash Speculation"
    desc = (
        "Two-band architecture diagram of the kora-rs-v27 native Rust CPU decoder and KoraFlash "
        "speculative execution. Top band: zero-allocation AVX-512 decode pipeline from KORA2 v2.0 "
        "memory-mapped weights with 64-byte header, SHA-256, per-tensor CRC32, and private 16-channel "
        "transposed Q4_0 pages (zero Python, BLAS, or GPU); through native ByteLevel BPE and "
        "pre-allocated lane state (KV slabs, 3-lag FP32 Canon ring, Witness copy history, Depth "
        "anchors, <|bos|> rewind, 0 heap allocations in decode); to Dual-Mode Sparse MoE execution "
        "(Batch 1 fused Shared plus Top-2 at 4,248 tok/s 103M and 2,024 tok/s 510M Q4_0, vs Batch 8-32 "
        "expert-grouped dispatch at 5,482 tok/s 103M B16 Q4_0); and final Tied LM plus DualCopyDoc "
        "ConfidenceGuard mix feeding greedy/top-p sampling and CLI or OpenAI HTTP/1.1 SSE transport. "
        "Bottom band: KoraFlash lossless speculative decode (--spec) where 5 pre-route RMS anchors "
        "and at most 256 committed history rows propose one draft token, a 2-slot masked verify "
        "island runs both tokens in one target pass using a 4th temporary Canon lag slot to protect "
        "the 3 committed lags, and exact target sampling either accepts both rows (2 target tokens "
        "per forward pass) or rejects cleanly by discarding the 4th temporary slot and leaving KV "
        "and Witness untouched for 100% lossless seeded parity."
    )
    s = Svg("krsdec", W, H, theme, title, desc)
    c = s.c
    blue, green, amber, line = c["blue"], c["green"], c["amber"], c["line"]
    surface = c["card"]

    # Header
    s.text(32, 42, title, 22.0, c["ink"], 700, max_w=W - 64)
    s.text(
        32,
        66,
        "Zero-allocation AVX-512 sparse MoE decode pipeline and exact lossless 1-proposal masked "
        "verification with rollback",
        13.0,
        c["ink2"],
        max_w=W - 64,
    )
    _stage(s, 24, 84, W - 48, H - 126)
    s.text(
        32,
        H - 18,
        "Ryzen 7 9800X3D (6 threads, AVX-512, Q4_0) \u00b7 0 heap allocations in 24 decode loops \u00b7 "
        "100% lossless distribution & seeded parity",
        11.5,
        c["ink3"],
        tabular=True,
        max_w=W - 64,
    )

    # ---- Top Band: Zero-Allocation Native CPU Decode Pipeline -------------
    tb_x, tb_y, tb_w, tb_h = 38, 98, 924, 304
    _panel(s, tb_x, tb_y, tb_w, tb_h, "Zero-Allocation Native CPU Decode Pipeline (kora-rs-v27)",
           "0 Python \u00b7 0 BLAS \u00b7 0 GPU")

    sw_c, s_gap = 206, 24
    sy0, sh_c = 138, 250
    sx_cols = [52 + i * (sw_c + s_gap) for i in range(4)]

    # Stage 1: KORA2 v2.0 mmap & Integrity
    s1 = sx_cols[0]
    s.rect(s1, sy0, sw_c, sh_c, surface, blue, sw=1.5, rx=6)
    s.text(s1 + sw_c / 2, sy0 + 23, "1. KORA2 v2.0 mmap", 13.0, blue, 700, anchor="middle", max_w=sw_c - 18)
    s.text(s1 + sw_c / 2, sy0 + 44, "64B header + SHA-256", 11.5, c["ink"], 600, anchor="middle", max_w=sw_c - 18)
    s.text(s1 + sw_c / 2, sy0 + 63, "Per-tensor CRC32 checked", 11.0, c["ink2"], anchor="middle", max_w=sw_c - 18)
    s.text(s1 + sw_c / 2, sy0 + 82, "Immutable zero-copy map", 11.0, c["ink2"], anchor="middle", max_w=sw_c - 18)
    s.rect(s1 + 10, sy0 + 98, sw_c - 20, 140, c["blue_fill"], blue, sw=1.1, rx=5)
    s.text(s1 + sw_c / 2, sy0 + 120, "AVX-512 16-ch Q4_0", 12.0, blue, 700, anchor="middle", max_w=sw_c - 28)
    s.text(s1 + sw_c / 2, sy0 + 142, "Private CoW transpose", 11.5, c["ink"], 600, anchor="middle", max_w=sw_c - 28)
    s.text(s1 + sw_c / 2, sy0 + 162, "1 FP16 scale / 16 channels", 11.0, c["ink2"], anchor="middle", max_w=sw_c - 28)
    s.text(s1 + sw_c / 2, sy0 + 182, "FP32 activations kept", 11.0, c["ink2"], anchor="middle", max_w=sw_c - 28)
    s.text(s1 + sw_c / 2, sy0 + 210, "0 Python \u00b7 0 BLAS \u00b7 0 GPU", 11.5, green, 700,
           anchor="middle", max_w=sw_c - 28)

    # Stage 2: Native ByteLevel BPE & Pre-Allocated Lane State
    s2 = sx_cols[1]
    s.rect(s2, sy0, sw_c, sh_c, surface, green, sw=1.5, rx=6)
    s.text(s2 + sw_c / 2, sy0 + 23, "2. BPE & Lane State", 13.0, green, 700, anchor="middle", max_w=sw_c - 18)
    s.text(s2 + sw_c / 2, sy0 + 44, "Native ByteLevel BPE (32K)", 11.5, c["ink"], 600, anchor="middle", max_w=sw_c - 18)
    s.text(s2 + sw_c / 2, sy0 + 63, "<|bos|> rewinds pos & lags", 11.0, c["ink2"], anchor="middle", max_w=sw_c - 18)
    s.rect(s2 + 10, sy0 + 82, sw_c - 20, 114, c["green_fill"], green, sw=1.1, rx=5)
    s.text(s2 + sw_c / 2, sy0 + 103, "Pre-Allocated Per-Lane", 12.0, green, 700, anchor="middle", max_w=sw_c - 28)
    s.text(s2 + sw_c / 2, sy0 + 125, "KV cache slabs (FP32)", 11.5, c["ink"], anchor="middle", max_w=sw_c - 28)
    s.text(s2 + sw_c / 2, sy0 + 145, "3-lag FP32 Canon ring", 11.5, c["ink"], anchor="middle", max_w=sw_c - 28)
    s.text(s2 + sw_c / 2, sy0 + 165, "Witness copy history", 11.5, c["ink"], anchor="middle", max_w=sw_c - 28)
    s.text(s2 + sw_c / 2, sy0 + 185, "5 DepthRoute anchors", 11.5, c["ink2"], anchor="middle", max_w=sw_c - 28)
    s.rect(s2 + 10, sy0 + 206, sw_c - 20, 32, c["green_fill"], green, sw=1.2, rx=16)
    s.text(s2 + sw_c / 2, sy0 + 226, "0 heap allocs in decode", 11.5, green, 700, anchor="middle", max_w=sw_c - 28)

    # Stage 3: Dual-Mode Sparse MoE Execution
    s3 = sx_cols[2]
    s.rect(s3, sy0, sw_c, sh_c, surface, blue, sw=1.5, rx=6)
    s.text(s3 + sw_c / 2, sy0 + 23, "3. Dual-Mode Sparse MoE", 12.5, blue, 700, anchor="middle", max_w=sw_c - 18)
    # B1 subcard
    s.rect(s3 + 10, sy0 + 38, sw_c - 20, 94, c["blue_fill"], blue, sw=1.1, rx=5)
    s.text(s3 + sw_c / 2, sy0 + 57, "Batch = 1 (Fused)", 12.0, blue, 700, anchor="middle", max_w=sw_c - 28)
    s.text(s3 + sw_c / 2, sy0 + 76, "Shared + Top-2 stacked", 11.0, c["ink2"], anchor="middle", max_w=sw_c - 28)
    s.text(s3 + sw_c / 2, sy0 + 96, "4,248 tok/s (103M Q4_0)", 11.5, c["ink"], 700,
           anchor="middle", tabular=True, max_w=sw_c - 28)
    s.text(s3 + sw_c / 2, sy0 + 115, "2,024 tok/s (510M Q4_0)", 11.5, c["ink"], 600,
           anchor="middle", tabular=True, max_w=sw_c - 28)
    # B8-32 subcard
    s.rect(s3 + 10, sy0 + 144, sw_c - 20, 94, c["green_fill"], green, sw=1.1, rx=5)
    s.text(s3 + sw_c / 2, sy0 + 163, "Batch 8\u201332 (Grouped)", 12.0, green, 700, anchor="middle", max_w=sw_c - 28)
    s.text(s3 + sw_c / 2, sy0 + 182, "Expert-sorted + barriers", 11.0, c["ink2"], anchor="middle", max_w=sw_c - 28)
    s.text(s3 + sw_c / 2, sy0 + 202, "5,482 tok/s B16 (103M)", 11.5, green, 700,
           anchor="middle", tabular=True, max_w=sw_c - 28)
    s.text(s3 + sw_c / 2, sy0 + 221, "2,075 tok/s B32 (510M)", 11.5, c["ink"], 600,
           anchor="middle", tabular=True, max_w=sw_c - 28)

    # Stage 4: Output Mix & Transport
    s4 = sx_cols[3]
    s.rect(s4, sy0, sw_c, sh_c, surface, line, sw=1.4, rx=6)
    s.text(s4 + sw_c / 2, sy0 + 23, "4. Output & Transport", 13.0, c["ink"], 700, anchor="middle", max_w=sw_c - 18)
    s.rect(s4 + 10, sy0 + 38, sw_c - 20, 82, c["amber_fill"], amber, sw=1.1, rx=5)
    s.text(s4 + sw_c / 2, sy0 + 57, "Tied LM + DualCopyDoc", 11.5, amber, 700, anchor="middle", max_w=sw_c - 28)
    s.text(s4 + sw_c / 2, sy0 + 77, "ConfidenceGuard \u03bb mix", 11.5, c["ink"], anchor="middle", max_w=sw_c - 28)
    s.text(s4 + sw_c / 2, sy0 + 97, "Greedy (T=0) / Top-p draw", 11.0, c["ink2"], anchor="middle", max_w=sw_c - 28)
    _arrow(s, [(s4 + sw_c / 2, sy0 + 120), (s4 + sw_c / 2, sy0 + 138)], line, size=6.0, sw=1.4)
    s.rect(s4 + 10, sy0 + 138, sw_c - 20, 100, c["endpoint"], c["endpoint_stroke"], sw=1.1, rx=5)
    s.text(s4 + sw_c / 2, sy0 + 161, "CLI & OpenAI HTTP/1.1", 12.0, c["on_endpoint"], 700,
           anchor="middle", max_w=sw_c - 28)
    s.text(s4 + sw_c / 2, sy0 + 183, "completions & chat API", 11.0, c["on_endpoint2"],
           anchor="middle", max_w=sw_c - 28)
    s.text(s4 + sw_c / 2, sy0 + 203, "SSE UTF-8 + stop buffer", 11.0, c["on_endpoint2"],
           anchor="middle", max_w=sw_c - 28)
    s.text(s4 + sw_c / 2, sy0 + 224, "1.52 MB static binary", 11.0, c["on_endpoint"], 600,
           anchor="middle", max_w=sw_c - 28)

    # Arrows across the 4 stages
    mid_top_y = sy0 + sh_c / 2
    for i in range(3):
        x_start = sx_cols[i] + sw_c
        x_end = sx_cols[i + 1]
        _arrow(s, [(x_start, mid_top_y), (x_end, mid_top_y)], line, size=6.5, sw=1.6)

    # ---- Bottom Band: KoraFlash Lossless Speculative Decode (--spec) ------
    bb_x, bb_y, bb_w, bb_h = 38, 418, 924, 320
    _panel(s, bb_x, bb_y, bb_w, bb_h, "KoraFlash Lossless Speculative Decode (--spec)",
           "1-proposal masked verify \u00b7 exact parity")

    # Step 1: KoraFlash Draft
    d_x, d_y, d_w, d_h = 52, 456, 232, 268
    s.rect(d_x, d_y, d_w, d_h, surface, blue, sw=1.5, rx=6)
    s.text(d_x + d_w / 2, d_y + 23, "Step 1: Draft Proposal", 13.0, blue, 700, anchor="middle", max_w=d_w - 20)

    # Committed inputs box
    s.rect(d_x + 12, d_y + 38, d_w - 24, 68, c["green_fill"], green, sw=1.1, rx=5)
    s.text(d_x + d_w / 2, d_y + 57, "5 Pre-Route RMS Anchors", 11.5, green, 700, anchor="middle", max_w=d_w - 32)
    s.text(d_x + d_w / 2, d_y + 77, "\u2264 256 committed history rows", 11.5, c["ink"], 600,
           anchor="middle", tabular=True, max_w=d_w - 32)
    s.text(d_x + d_w / 2, d_y + 95, "Rolling KoraFlash KV ring", 11.0, c["ink2"], anchor="middle", max_w=d_w - 32)

    _arrow(s, [(d_x + d_w / 2, d_y + 106), (d_x + d_w / 2, d_y + 124)], green, size=6.0, sw=1.4)

    # KoraFlash Head box
    s.rect(d_x + 12, d_y + 124, d_w - 24, 72, c["blue_fill"], blue, sw=1.1, rx=5)
    s.text(d_x + d_w / 2, d_y + 144, "KoraFlash Head (6.89M)", 12.0, blue, 700, anchor="middle", max_w=d_w - 32)
    s.text(d_x + d_w / 2, d_y + 164, "emb(x_{t}) + [MASK] token", 11.5, c["ink"], anchor="middle", max_w=d_w - 32)
    s.text(d_x + d_w / 2, d_y + 183, "1-layer ReLU\u00b2 masked pass", 11.0, c["ink2"], anchor="middle", max_w=d_w - 32)

    _arrow(s, [(d_x + d_w / 2, d_y + 196), (d_x + d_w / 2, d_y + 212)], blue, size=6.0, sw=1.4)

    # Proposed token output box
    s.rect(d_x + 12, d_y + 212, d_w - 24, 46, surface, blue, sw=1.3, rx=5)
    s.text(d_x + d_w / 2, d_y + 231, "Proposes x\u0302_{t+1} (argmax)", 12.0, blue, 700,
           anchor="middle", max_w=d_w - 32)
    s.text(d_x + d_w / 2, d_y + 249, "<|bos|> falls back safely", 11.0, c["ink3"], anchor="middle", max_w=d_w - 32)

    # Arrow Step 1 -> Step 2
    _arrow(s, [(d_x + d_w, 590), (312, 590)], blue, size=6.5, sw=1.7)

    # Step 2: 2-Position Masked Verify Island + 4th Temp Canon Slot
    v_x, v_y, v_w, v_h = 312, 456, 266, 268
    s.rect(v_x, v_y, v_w, v_h, surface, blue, sw=1.6, rx=6)
    s.text(v_x + v_w / 2, v_y + 23, "Step 2: 2-Slot Verify Island", 13.0, blue, 700, anchor="middle", max_w=v_w - 20)
    s.text(v_x + v_w / 2, v_y + 42, "One batched target pass over [x_{t}, x\u0302_{t+1}]", 11.0, c["ink2"],
           anchor="middle", max_w=v_w - 20)

    # Two island slots side by side
    sl_w, sl_y, sl_h = 112, v_y + 54, 48
    s.rect(v_x + 14, sl_y, sl_w, sl_h, c["green_fill"], green, sw=1.2, rx=5)
    s.text(v_x + 14 + sl_w / 2, sl_y + 20, "Row 0: x_{t}", 12.0, green, 700, anchor="middle", max_w=sl_w - 14)
    s.text(v_x + 14 + sl_w / 2, sl_y + 38, "Pending token", 11.0, c["ink2"], anchor="middle", max_w=sl_w - 14)

    s.rect(v_x + v_w - 14 - sl_w, sl_y, sl_w, sl_h, c["amber_fill"], amber, sw=1.3, rx=5, dash="4 3")
    s.text(v_x + v_w - 14 - sl_w / 2, sl_y + 20, "Row 1: x\u0302_{t+1}", 12.0, amber, 700,
           anchor="middle", max_w=sl_w - 14)
    s.text(v_x + v_w - 14 - sl_w / 2, sl_y + 38, "Draft proposal", 11.0, c["ink2"], anchor="middle", max_w=sl_w - 14)

    # 4-slot CanonConv protection ring box
    cn_x, cn_y, cn_w, cn_h = v_x + 14, v_y + 116, v_w - 28, 92
    s.rect(cn_x, cn_y, cn_w, cn_h, c["amber_fill"], amber, sw=1.2, rx=5)
    s.text(cn_x + cn_w / 2, cn_y + 19, "4-Slot CanonConv Lag Ring", 11.5, amber, 700,
           anchor="middle", max_w=cn_w - 16)
    cell_w, cell_gap = 50, 6
    c_start = cn_x + (cn_w - (4 * cell_w + 3 * cell_gap)) / 2
    for idx_c, (clab, cfill, cstr, cdash) in enumerate((
        ("Lag 3", c["green_fill"], green, None),
        ("Lag 2", c["green_fill"], green, None),
        ("Lag 1", c["green_fill"], green, None),
        ("Temp 4", surface, amber, "3 2"),
    )):
        cx_cell = c_start + idx_c * (cell_w + cell_gap)
        s.rect(cx_cell, cn_y + 29, cell_w, 30, cfill, cstr, sw=1.2, rx=4, dash=cdash)
        s.text(cx_cell + cell_w / 2, cn_y + 48, clab, 11.0, cstr, 700, anchor="middle", max_w=cell_w - 6)
    s.text(cn_x + cn_w / 2, cn_y + 78, "4th temp slot shields 3 committed lags", 11.0, c["ink"], 600,
           anchor="middle", max_w=cn_w - 12)

    # Exact target draw box at bottom of Step 2
    s.rect(v_x + 14, v_y + 218, v_w - 28, 38, surface, line, sw=1.3, rx=5)
    s.text(v_x + v_w / 2, v_y + 241, "Sample y_{t+1} from Row 0 P_{target}", 11.5, c["ink"], 700,
           anchor="middle", max_w=v_w - 36)

    # Fork from Step 2 -> Step 3A (Accept) & Step 3B (Reject)
    fork_x, fork_y = 594, 590
    s.path([(v_x + v_w, fork_y), (fork_x, fork_y)], line, sw=1.6)
    _dot(s, fork_x, fork_y, line, r=3.0)

    b_x, b_w = 614, 334
    # Step 3A: ACCEPT (Green)
    ac_y, ac_h = 456, 126
    _arrow(s, [(fork_x, fork_y), (fork_x, ac_y + ac_h / 2), (b_x, ac_y + ac_h / 2)], green, size=6.5, sw=1.7)
    s.rect(b_x, ac_y, b_w, ac_h, c["green_fill"], green, sw=1.7, rx=6)
    ab_w = _badge(s, b_x + b_w - 12, ac_y + 22, "y_{t+1} = x\u0302_{t+1}", surface, green, stroke=green, size=11.0)
    s.text(b_x + 14, ac_y + 26, "Step 3A: ACCEPT", 13.0, green, 700, max_w=b_w - ab_w - 32)
    s.text(b_x + 14, ac_y + 52, "Draw bonus token y_{t+2} from Row 1 logits", 11.5, c["ink"], 600, max_w=b_w - 28)
    s.text(b_x + 14, ac_y + 72, "Commit 2 rows to KV, Canon ring, Witness & Flash", 11.0, c["ink2"],
           max_w=b_w - 28)
    s.rect(b_x + 12, ac_y + 86, b_w - 24, 28, surface, green, sw=1.1, rx=5)
    s.text(b_x + b_w / 2, ac_y + 104, "2 exact target tokens emitted in 1 forward pass", 11.5, green, 700,
           anchor="middle", max_w=b_w - 36)

    # Step 3B: REJECT (Amber)
    rj_y, rj_h = 598, 126
    _arrow(s, [(fork_x, fork_y), (fork_x, rj_y + rj_h / 2), (b_x, rj_y + rj_h / 2)], amber, size=6.5, sw=1.7)
    s.rect(b_x, rj_y, b_w, rj_h, c["amber_fill"], amber, sw=1.7, rx=6)
    rb_w = _badge(s, b_x + b_w - 12, rj_y + 22, "y_{t+1} \u2260 x\u0302_{t+1}", surface, amber, stroke=amber, size=11.0)
    s.text(b_x + 14, rj_y + 26, "Step 3B: REJECT", 13.0, amber, 700, max_w=b_w - rb_w - 32)
    s.text(b_x + 14, rj_y + 52, "Discard 4th temp Canon slot; stop at Row 0", 11.5, c["ink"], 600, max_w=b_w - 28)
    s.text(b_x + 14, rj_y + 72, "KV slabs, Witness & Flash \u2264256 ring stay untouched", 11.0, c["ink2"],
           max_w=b_w - 28)
    s.rect(b_x + 12, rj_y + 86, b_w - 24, 28, surface, amber, sw=1.1, rx=5)
    s.text(b_x + b_w / 2, rj_y + 104, "Exact y_{t+1} emitted \u00b7 100% lossless seeded parity", 11.5, amber, 700,
           anchor="middle", max_w=b_w - 36)

    return s.render()


# ---------------------------------------------------------------------------
# Verification helpers & CLI
# ---------------------------------------------------------------------------


def _contrast_ratio(fg: str, bg: str) -> float:
    def lum(col: str) -> float:
        rgb = [int(col[j : j + 2], 16) / 255.0 for j in (1, 3, 5)]
        ch = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]

    a, b = lum(fg), lum(bg)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def verify_svg(name: str, theme: str, source: str) -> tuple[list[str], float]:
    """Verify XML validity, <desc>, contrast >= 4.5:1, zero overlaps, zero clipping, zero banned tokens."""
    root = ET.fromstring(source)
    ids = {e.attrib["id"] for e in root.iter() if "id" in e.attrib}
    if root.get("role") != "img" or not set(root.attrib.get("aria-labelledby", "").split()) <= ids:
        raise ValueError(f"{name}_{theme}: missing accessible title/desc aria-labelledby")

    desc_nodes = [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == "desc"]
    if not desc_nodes or not "".join(desc_nodes[0].itertext()).strip():
        raise ValueError(f"{name}_{theme}: missing <desc>")

    # Check disallowed Cyrillic, Windows drive paths, or internal flag codes across title/desc/text
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag in ("title", "desc", "text"):
            blob = "".join(el.itertext())
            if re.search(r"[\u0400-\u04ff]", blob):
                raise ValueError(f"{name}_{theme}: Cyrillic text disallowed in {blob!r}")
            if re.search(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]", blob):
                raise ValueError(f"{name}_{theme}: Windows drive path disallowed in {blob!r}")
            if re.search(r"(?<![A-Za-z0-9_.])(?:[edv][1-5]|j3)(?![A-Za-z0-9_.])", blob, re.I):
                raise ValueError(f"{name}_{theme}: internal flag code disallowed in {blob!r}")

    surfaces: list[tuple[float, float, float, float, str]] = []
    boxes: list[tuple[float, float, float, float, str]] = []
    labels: list[str] = []
    ratios: list[float] = []
    vw = float(root.get("width"))
    vh = float(root.get("height"))

    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "rect" and el.get("fill", "").startswith("#"):
            rx0 = float(el.get("x", 0))
            ry0 = float(el.get("y", 0))
            rw = float(el.get("width"))
            rh = float(el.get("height"))
            surfaces.append((rx0, ry0, rx0 + rw, ry0 + rh, el.get("fill")))
        elif tag == "text":
            txt = "".join(el.itertext())
            sz = float(el.get("font-size"))
            wt = int(el.get("font-weight", 400))
            x = float(el.get("x"))
            y = float(el.get("y"))
            anc = el.get("text-anchor", "start")
            w = _text_width(txt, sz, wt)
            x0 = x - w if anc == "end" else (x - w / 2 if anc == "middle" else x)
            x1 = x0 + w
            y0, y1 = y - 0.78 * sz, y + 0.22 * sz
            if x0 < 0 or x1 > vw or y0 < 0 or y1 > vh:
                raise ValueError(f"{name}_{theme}: text clipped outside canvas: {txt!r} ({x0:.1f}..{x1:.1f})")
            yc = y - 0.35 * sz
            surf_hit = next(
                ((sx0, sy0, sx1, sy1, col) for sx0, sy0, sx1, sy1, col in reversed(surfaces)
                 if sx0 <= x <= sx1 and sy0 <= yc <= sy1),
                None,
            )
            if surf_hit is None:
                raise ValueError(f"{name}_{theme}: no covering rect for {txt!r}")
            sx0, sy0, sx1, sy1, shade = surf_hit
            # Verify full text box stays inside its enclosing card/surface horizontally
            if x0 < sx0 - 0.5 or x1 > sx1 + 0.5:
                raise ValueError(
                    f"{name}_{theme}: text {txt!r} ({x0:.1f}..{x1:.1f}) overflows container ({sx0:.1f}..{sx1:.1f})"
                )
            ratio = _contrast_ratio(el.get("fill"), shade)
            if ratio < 4.5 or sz < 11.0:
                raise ValueError(f"{name}_{theme}: {txt!r} {sz}px contrast {ratio:.3f}:1 on {shade}")
            labels.append(txt)
            ratios.append(ratio)
            boxes.append((x0, y0, x1, y1, txt))

    for i, (ax0, ay0, ax1, ay1, atxt) in enumerate(boxes):
        for bx0, by0, bx1, by1, btxt in boxes[i + 1 :]:
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                raise ValueError(f"{name}_{theme}: text overlap {atxt!r} vs {btxt!r}")

    return labels, min(ratios)


FIGURES = {
    "kora_v30_training_dynamics": build_v30_training_dynamics,
    "kora_rs_decoder_speculative": build_kora_rs_decoder_speculative,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--verify-only", action="store_true", help="verify SVGs without writing files")
    args = parser.parse_args(argv)

    from render_diagrams import Svg, inspect_svg

    for name, builder in FIGURES.items():
        first_labels = None
        for theme in ("light", "dark"):
            svg_text = builder(theme, Svg)
            labels, min_ratio = verify_svg(name, theme, svg_text)
            _, inspect_ratio = inspect_svg(name, theme, svg_text)
            if first_labels is not None and labels != first_labels:
                raise ValueError(f"{name}: light and dark labels differ")
            first_labels = labels
            out_path = OUT / f"{name}_{theme}.svg"
            if not args.verify_only:
                out_path.write_bytes(svg_text.encode("utf-8"))
            print(
                f"{out_path.name}: {len(labels)} labels, min contrast {min(min_ratio, inspect_ratio):.3f}:1"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
