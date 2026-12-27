"""Minimalist GitHub-neutral monograph SVGs for Kora v4.0 Hybrid-Loop, Burn/CubeCL Vulkan, and 1 GiB Chinchilla.

Exports:
    build_chinchilla_1gib_tournament(theme: str, rd=None) -> str
    build_v40_hybrid_loop_architecture(theme: str, rd=None) -> str
    build_v40_burn_benchmarks(theme: str, rd=None) -> str
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

from _charts_readme_minimal_svgs import MINUS, MONO, SANS, _ChartSvg, _get_rd, _lin, _num


def _border(theme: str) -> str:
    return "#262C36" if theme == "dark" else "#D0D7DE"


def _surface_tint(theme: str, accent: str) -> str:
    tints = {
        "dark": {
            "blue": "#131C28",
            "green": "#111E1A",
            "amber": "#1E1713",
            "violet": "#171724",
            "neutral": "#161B22",
        },
        "light": {
            "blue": "#F2F6FC",
            "green": "#EFF7F3",
            "amber": "#FBF4EE",
            "violet": "#F4F3FA",
            "neutral": "#F6F8FA",
        },
    }
    return tints[theme][accent]


# ---------------------------------------------------------------------------
# 1. Kora v4.0 Hybrid-Loop Architecture
# ---------------------------------------------------------------------------


def build_v40_hybrid_loop_architecture(theme: str, rd=None) -> str:
    """Build minimalist monograph schematic of Kora v4.0 Hybrid-Loop (3:1 DeltaNet + 2x Recurrent Core)."""
    rd = _get_rd(rd)
    W, H = 1040, 776
    title = "Kora v4.0 Hybrid-Loop Architecture"
    desc = (
        "Minimalist monograph architecture diagram of Kora v4.0 Hybrid-Loop combining 3:1 Grouped Gated "
        "DeltaNet with global GQA and an iso-stored 2x recurrent core (18 effective layers from 12 stored "
        "layers at 25.44M weights). Left panel shows the 12-layer hybrid schedule with the middle 6 blocks "
        "looped twice via a learned pass cue while reusing shared Multi-Anchor Value Routes. Center panel "
        "details one Grouped Gated DeltaNet block with SiLU-activated L2-normalized Q and K, Householder "
        "write strength beta in (0, 2) for negative eigenvalues, exact BOS state reset, and 12 fused CubeCL "
        "SPIR-V kernels in 15.38 KiB LDS. Right panel compares live 4K FP32 KV cache across Arena and "
        "Flagship presets, showing 57.5 percent to 74.4 percent KV reduction."
    )

    c = rd.THEMES[theme]
    border = _border(theme)
    blue = rd.text_ink(c, c["blue"])
    green = rd.text_ink(c, c["green"])
    amber = rd.text_ink(c, c["amber"])
    violet = "#9E97D9" if theme == "dark" else "#5E52A8"
    ink = c["ink"]
    ink2 = c["ink2"]
    ink3 = c["ink3"]
    hair = c["hair"]
    panel = c["panel"]
    canvas = c["canvas"]
    blue_fill = _surface_tint(theme, "blue")
    green_fill = _surface_tint(theme, "green")
    amber_fill = _surface_tint(theme, "amber")
    violet_fill = _surface_tint(theme, "violet")
    neut_fill = _surface_tint(theme, "neutral")

    items: list[str] = []

    def rect(x, y, w, h, fill, stroke=None, sw=1.0, rx=0.0, dash=None):
        a = f'<rect x="{_num(x)}" y="{_num(y)}" width="{_num(w)}" height="{_num(h)}"'
        if rx:
            a += f' rx="{_num(rx)}"'
        a += f' fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{_num(sw)}"'
            if dash:
                a += f' stroke-dasharray="{dash}"'
        items.append(a + "/>")

    def line(x1, y1, x2, y2, stroke, sw=1.0, dash=None, marker=None):
        a = (
            f'<line x1="{_num(x1)}" y1="{_num(y1)}" x2="{_num(x2)}" y2="{_num(y2)}" '
            f'stroke="{stroke}" stroke-width="{_num(sw)}"'
        )
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if marker:
            a += f' marker-end="url(#{marker})"'
        items.append(a + "/>")

    def path(d, stroke, sw=1.35, dash=None, marker=None):
        a = f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{_num(sw)}" stroke-linecap="round" stroke-linejoin="round"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if marker:
            a += f' marker-end="url(#{marker})"'
        items.append(a + "/>")

    def txt(x, y, s, size, fill, weight=400, anchor="start", mono=False):
        sz = max(11.0, float(size))
        cls = ' class="m"' if mono else ""
        a = f'<text x="{_num(x)}" y="{_num(y)}" font-size="{_num(sz)}" fill="{fill}"'
        if weight != 400:
            a += f' font-weight="{weight}"'
        if anchor != "start":
            a += f' text-anchor="{anchor}"'
        items.append(f"{a}{cls}>{escape(s)}</text>")

    def pill(x_right, y_mid, label, fill, tcol, stroke):
        w = max(rd.text_width(label, 11.0, 600), len(label) * 6.8) + 18
        rect(x_right - w, y_mid - 11, w, 22, fill, stroke=stroke, sw=1.0, rx=11.0)
        txt(x_right - w / 2, y_mid + 3.8, label, 11.0, tcol, weight=600, anchor="middle", mono=True)

    # Header
    txt(28, 40, title, 21.5, ink, weight=700)
    pill(W - 28, 33, "3:1 DELTANET + 2x LOOP", blue_fill, blue, border)
    txt(
        28,
        62,
        "Grouped Gated DeltaNet with Householder reflection, iso-stored 18-layer recurrent core & O(1) live KV state",
        12.5,
        ink2,
    )

    # 3 Column Cards
    cy, ch = 82, 650
    lx, lw = 28, 286
    mx, mw = 330, 396
    rx, rw = 742, 270

    for x0, w0, htitle, hmeta, hcol in (
        (lx, lw, "3:1 Stack & 2x Loop", "12 -> 18L", blue),
        (mx, mw, "Grouped Gated DeltaNet Block", "O(1) STATE", green),
        (rx, rw, "Live 4K KV Cache", "FP32 EXACT", violet),
    ):
        rect(x0, cy, w0, ch, panel, stroke=border, sw=1.0, rx=12.0)
        txt(x0 + 16, cy + 27, htitle, 13.8, ink, weight=600)
        txt(x0 + w0 - 16, cy + 26, hmeta, 11.0, hcol, weight=600, anchor="end", mono=True)
        line(x0 + 14, cy + 40, x0 + w0 - 14, cy + 40, hair, sw=1.0)

    # =========================================================================
    # LEFT COLUMN: 12 Stored Layers -> 18 Effective Layers (3:1 + 2x Loop)
    # =========================================================================
    # Entry zone (L0..L2)
    bx, bw = lx + 14, 188
    txt(bx, cy + 60, "ENTRY BLOCKS (1x PASS)", 11.0, ink3, weight=600, mono=True)
    for idx, lbl in enumerate(("L0 DeltaNet + Val Anchor", "L1 DeltaNet + Engram", "L2 DeltaNet + MoE")):
        y0 = cy + 70 + idx * 32
        rect(bx, y0, bw, 25, blue_fill, stroke=blue, sw=1.0, rx=6.0)
        txt(bx + 8, y0 + 16.5, lbl, 11.0, ink, weight=500, mono=True)

    # Down arrow Entry -> Core
    line(bx + bw / 2, cy + 161, bx + bw / 2, cy + 178, ink3, sw=1.2, marker="v4-arr")

    # Recurrent Core frame (L3..L8)
    core_y, core_h = cy + 182, 236
    rect(bx - 6, core_y, bw + 12, core_h, canvas, stroke=green, sw=1.2, rx=10.0, dash="5 3")
    txt(bx + 2, core_y + 18, "RECURRENT CORE (2x PASS)", 11.0, green, weight=700, mono=True)

    core_layers = (
        ("L3 Global GQA + SemBank", True),
        ("L4 DeltaNet + MoE", False),
        ("L5 DeltaNet + MoE", False),
        ("L6 DeltaNet + SemBank", False),
        ("L7 Global GQA + MoE", True),
        ("L8 DeltaNet + MoE", False),
    )
    for idx, (lbl, is_gqa) in enumerate(core_layers):
        y0 = core_y + 28 + idx * 33
        fl = amber_fill if is_gqa else blue_fill
        st = amber if is_gqa else blue
        rect(bx, y0, bw, 26, fl, stroke=st, sw=1.0, rx=6.0)
        txt(bx + 8, y0 + 17, lbl, 11.0, ink, weight=600 if is_gqa else 500, mono=True)

    # Feedback Loop Arrow on the right of Core
    loop_x = bx + bw + 22
    path(
        f"M {_num(bx + bw + 6)} {_num(core_y + core_h - 24)} "
        f"L {_num(loop_x)} {_num(core_y + core_h - 24)} "
        f"L {_num(loop_x)} {_num(core_y + 40)} "
        f"L {_num(bx + bw + 8)} {_num(core_y + 40)}",
        green,
        sw=1.5,
        marker="v4-arr-green",
    )
    # Loop callout box centered on loop rail, cleanly inside card
    box_x = bx + bw + 10
    box_w = lx + lw - 10 - box_x
    rect(box_x, core_y + 84, box_w, 92, green_fill, stroke=green, sw=1.0, rx=8.0)
    txt(box_x + box_w / 2, core_y + 104, "Pass 2", 11.0, green, weight=700, anchor="middle", mono=True)
    txt(box_x + box_w / 2, core_y + 123, "+Loop", 11.0, ink2, anchor="middle", mono=True)
    txt(box_x + box_w / 2, core_y + 139, "Cue", 11.0, ink2, anchor="middle", mono=True)
    txt(box_x + box_w / 2, core_y + 157, "+Val", 11.0, ink3, anchor="middle", mono=True)
    txt(box_x + box_w / 2, core_y + 171, "Route", 11.0, ink3, anchor="middle", mono=True)

    # Down arrow Core -> Exit
    line(bx + bw / 2, core_y + core_h, bx + bw / 2, core_y + core_h + 18, ink3, sw=1.2, marker="v4-arr")

    # Exit zone (L9..L11)
    ex_y = core_y + core_h + 22
    txt(bx, ex_y + 12, "EXIT BLOCKS (1x PASS)", 11.0, ink3, weight=600, mono=True)
    exit_layers = (
        ("L9 DeltaNet + SemBank", False),
        ("L10 DeltaNet + Engram", False),
        ("L11 Global GQA + CopyDoc", True),
    )
    for idx, (lbl, is_gqa) in enumerate(exit_layers):
        y0 = ex_y + 22 + idx * 32
        fl = amber_fill if is_gqa else blue_fill
        st = amber if is_gqa else blue
        rect(bx, y0, bw, 25, fl, stroke=st, sw=1.0, rx=6.0)
        txt(bx + 8, y0 + 16.5, lbl, 11.0, ink, weight=600 if is_gqa else 500, mono=True)

    # Bottom summary box on left
    rect(lx + 14, cy + ch - 82, lw - 28, 68, neut_fill, stroke=border, sw=1.0, rx=8.0)
    txt(lx + 24, cy + ch - 60, "Iso-Stored Depth Scaling", 11.5, ink, weight=600)
    txt(lx + 24, cy + ch - 42, "25.44M stored (+0.037% vs v3.0)", 11.0, green, weight=600, mono=True)
    txt(lx + 24, cy + ch - 25, "Fresh MoE routing on Pass 2", 11.0, ink3)

    # =========================================================================
    # CENTER COLUMN: Mechanistic Inside of One Grouped Gated DeltaNet Block
    # =========================================================================
    cx = mx + mw / 2

    # 1. Input streams + Canon4
    y1 = cy + 56
    rect(mx + 22, y1, mw - 44, 42, neut_fill, stroke=border, sw=1.0, rx=8.0)
    txt(cx, y1 + 17, "Two-Stream mHC2 Read -> RMSNorm", 12.0, ink, weight=600, anchor="middle")
    txt(cx, y1 + 33, "4-Tap BOS-Reset Causal Canon4 Convolution", 11.0, ink3, anchor="middle", mono=True)
    line(cx, y1 + 42, cx, y1 + 60, ink3, sw=1.2, marker="v4-arr")

    # 2. Three parallel projection cards: Q/K, V, Gates
    y2, h2 = y1 + 64, 92
    pw1, pw2, pw3 = 120, 116, 120
    px1 = mx + 14
    px2 = px1 + pw1 + 6
    px3 = px2 + pw2 + 6

    rect(px1, y2, pw1, h2, blue_fill, stroke=blue, sw=1.0, rx=8.0)
    txt(px1 + pw1 / 2, y2 + 19, "Q & K Paths", 11.5, blue, weight=700, anchor="middle")
    txt(px1 + pw1 / 2, y2 + 38, "QK-RMSNorm", 11.0, ink, anchor="middle", mono=True)
    txt(px1 + pw1 / 2, y2 + 55, "SiLU Feature", 11.0, green, weight=600, anchor="middle", mono=True)
    txt(px1 + pw1 / 2, y2 + 72, "L2 Normalize", 11.0, ink2, anchor="middle", mono=True)
    txt(px1 + pw1 / 2, y2 + 86, "(no RoPE)", 11.0, ink3, anchor="middle")

    rect(px2, y2, pw2, h2, amber_fill, stroke=amber, sw=1.0, rx=8.0)
    txt(px2 + pw2 / 2, y2 + 19, "Value Path", 11.5, amber, weight=700, anchor="middle")
    txt(px2 + pw2 / 2, y2 + 39, "Multi-Anchor", 11.0, ink, anchor="middle", mono=True)
    txt(px2 + pw2 / 2, y2 + 56, "Value Route", 11.0, ink, anchor="middle", mono=True)
    txt(px2 + pw2 / 2, y2 + 74, "Published pre-", 11.0, ink3, anchor="middle")
    txt(px2 + pw2 / 2, y2 + 87, "state update", 11.0, ink3, anchor="middle")

    rect(px3, y2, pw3, h2, violet_fill, stroke=violet, sw=1.0, rx=8.0)
    txt(px3 + pw3 / 2, y2 + 19, "Delta Gates", 11.5, violet, weight=700, anchor="middle")
    txt(px3 + pw3 / 2, y2 + 39, "alpha: decay", 11.0, ink, anchor="middle", mono=True)
    txt(px3 + pw3 / 2, y2 + 55, "tau 64..4096", 11.0, ink3, anchor="middle", mono=True)
    txt(px3 + pw3 / 2, y2 + 73, "beta in (0,2)", 11.0, violet, weight=600, anchor="middle", mono=True)
    txt(px3 + pw3 / 2, y2 + 87, "Householder", 11.0, ink3, anchor="middle")

    for px_mid in (px1 + pw1 / 2, px2 + pw2 / 2, px3 + pw3 / 2):
        line(px_mid, y2 + h2, px_mid, y2 + h2 + 18, ink3, sw=1.2, marker="v4-arr")

    # 3. Fused Chunked WY State Core
    y3, h3 = y2 + h2 + 22, 184
    rect(mx + 14, y3, mw - 28, h3, green_fill, stroke=green, sw=1.35, rx=10.0)
    txt(mx + 26, y3 + 24, "Fused Chunked WY State Core", 13.0, green, weight=700)
    txt(mx + mw - 26, y3 + 23, "CHUNK=32", 11.0, green, weight=600, anchor="end", mono=True)
    line(mx + 24, y3 + 34, mx + mw - 24, y3 + 34, hair, sw=1.0)

    # Equation box inside core
    rect(mx + 22, y3 + 44, mw - 44, 46, canvas, stroke=border, sw=1.0, rx=7.0)
    txt(cx, y3 + 63, f"S_t = \u03b1_t S_(t{MINUS}1) + \u03b2_t (v_t {MINUS} S_(t{MINUS}1) k_t) k_t^T", 11.0, ink, weight=600, anchor="middle", mono=True)
    txt(cx, y3 + 81, "o_(h,t) = S_t q_(h,t)  |  BOS Reset: S_t = 0", 11.0, ink2, anchor="middle", mono=True)

    # Key mathematical & systems invariants
    txt(mx + 26, y3 + 111, "Householder reflection:", 11.5, ink, weight=600)
    txt(mx + 26, y3 + 128, "(1 - beta) in (-1, 1) -> negative eigenvalues,", 11.0, ink2, mono=True)
    txt(mx + 26, y3 + 144, "spectral norm <= alpha < 1 (guaranteed stable).", 11.0, ink3, mono=True)
    txt(mx + 26, y3 + 167, "12 CubeCL kernels · <= 15.38 KiB LDS · 0 atomics", 11.0, green, weight=600, mono=True)

    line(cx, y3 + h3, cx, y3 + h3 + 18, ink3, sw=1.2, marker="v4-arr")

    # 4. Output Gate + mHC2 Write
    y4, h4 = y3 + h3 + 22, 48
    rect(mx + 22, y4, mw - 44, h4, neut_fill, stroke=border, sw=1.0, rx=8.0)
    txt(cx, y4 + 19, "Per-Head Sigmoid OutputGate -> Linear Out", 11.8, ink, weight=600, anchor="middle")
    txt(cx, y4 + 37, "Two-Stream mHC2 Residual Write (max norm 1.000)", 11.0, ink3, anchor="middle", mono=True)

    line(cx, y4 + h4, cx, y4 + h4 + 18, ink3, sw=1.2, marker="v4-arr")

    # 5. Parallel Shared + Top-2 Sparse MoE
    y5, h5 = y4 + h4 + 22, 62
    rect(mx + 22, y5, mw - 44, h5, blue_fill, stroke=blue, sw=1.0, rx=8.0)
    txt(cx, y5 + 21, "Canon4 -> Shared + Top-2 Sparse ReLU² MoE", 12.0, blue, weight=700, anchor="middle")
    txt(cx, y5 + 40, "Dynamic top-2 expert selection runs freshly on each", 11.0, ink2, anchor="middle")
    txt(cx, y5 + 54, "recurrent loop pass without adding stored weights", 11.0, ink3, anchor="middle")

    # =========================================================================
    # RIGHT COLUMN: Live 4K KV Cache & O(1) Recurrent Memory
    # =========================================================================
    def kv_bar_block(y_top, heading, rows, max_mib):
        txt(rx + 16, y_top, heading, 11.5, ink, weight=700)
        bar_x, bar_w = rx + 16, rw - 32
        for idx, (label, mib, delta_txt, col, bold) in enumerate(rows):
            ry0 = y_top + 16 + idx * 54
            txt(bar_x, ry0 + 11, label, 11.0, col if bold else ink2, weight=700 if bold else 500)
            txt(bar_x + bar_w, ry0 + 11, f"{mib:.2f} MiB", 11.0, col if bold else ink2, weight=700 if bold else 500, anchor="end", mono=True)
            rect(bar_x, ry0 + 18, bar_w, 10, hair, rx=5.0)
            rect(bar_x, ry0 + 18, max(10.0, bar_w * (mib / max_mib)), 10, col, rx=5.0)
            txt(bar_x + bar_w, ry0 + 41, delta_txt, 11.0, col if bold else ink3, weight=600 if bold else 400, anchor="end", mono=True)

    kv_bar_block(
        cy + 62,
        "Arena 25M (4K context, FP32)",
        (
            ("v3.0 All-GQA (12L)", 48.00, "baseline (12 GQA)", c["neutral"], False),
            ("v4.0 Hybrid-Loop (18L)", 20.41, f"{MINUS}57.5% KV (+50% depth)", green, True),
            ("v4.0 Hybrid (12L)", 12.28, f"{MINUS}74.4% KV (3 GQA + 9 DN)", blue, True),
        ),
        48.0,
    )

    line(rx + 14, cy + 250, rx + rw - 14, cy + 250, hair, sw=1.0)

    kv_bar_block(
        cy + 272,
        "Flagship 510M (4K context, FP32)",
        (
            ("v3.0 All-GQA (14L)", 112.00, "baseline (14 GQA)", c["neutral"], False),
            ("v4.0 Hybrid-Loop (22L)", 49.00, f"{MINUS}56.3% KV (+57% depth)", green, True),
            ("v4.0 Hybrid (14L)", 32.63, f"{MINUS}70.9% KV (4 GQA + 10 DN)", blue, True),
        ),
        112.0,
    )

    # Bottom O(1) memory verification card
    oy = cy + 470
    rect(rx + 14, oy, rw - 28, 166, neut_fill, stroke=border, sw=1.0, rx=9.0)
    txt(rx + 24, oy + 22, "Verified O(1) KoraKvCache", 12.0, violet, weight=700)
    line(rx + 24, oy + 32, rx + rw - 24, oy + 32, hair, sw=1.0)
    notes = (
        ("DeltaNet state / layer:", ink2, 600, False),
        ("32 KiB Arena · 64 KiB 510M", green, 600, True),
        ("GQA buffers on DN layers:", ink2, 600, False),
        ("0 allocations (verified)", blue, 600, True),
        ("32K Arena Hybrid KV:", ink2, 600, False),
        (f"96.3 vs 384.0 MiB ({MINUS}74.9%)", ink, 600, True),
        ("Prefill/decode parity:", ink2, 600, False),
        ("0.00e0–2.98e-8 vs full fwd", ink3, 400, True),
    )
    for i, (line_txt, col, wt, is_mono) in enumerate(notes):
        txt(rx + 24, oy + 50 + i * 15.5, line_txt, 11.0, col, weight=wt, mono=is_mono)

    # Footer on seamless canvas
    txt(
        28,
        H - 18,
        "Kora v4.0 Hybrid-Loop preserves Tri-Memory (SkipHashEngram, LatinXOR SharedSemBank, DualCopyDoc + Witness) and exact BOS document isolation.",
        11.0,
        ink3,
    )

    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="v4arch-t v4arch-d">',
        f'<title id="v4arch-t">{escape(title)}</title>',
        f'<desc id="v4arch-d">{escape(desc)}</desc>',
        "<defs>",
        f"<style>text{{font-family:{SANS}}}.m{{font-family:{MONO};font-variant-numeric:tabular-nums}}</style>",
        f'<marker id="v4-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">',
        f'  <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{ink3}"/>',
        "</marker>",
        f'<marker id="v4-arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">',
        f'  <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{green}"/>',
        "</marker>",
        "</defs>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{canvas}"/>',
    ]
    return "\n".join(head + items + ["</svg>"]) + "\n"


# ---------------------------------------------------------------------------
# 2. Kora v4.0 Hybrid-Loop & Pure-Rust Burn / CubeCL Vulkan Benchmarks
# ---------------------------------------------------------------------------


def build_v40_burn_benchmarks(theme: str, rd=None) -> str:
    """Build minimalist monograph 4-panel chart for Kora v4.0 two-seed proof & Burn/CubeCL speedups."""
    rd = _get_rd(rd)
    W, H = 1040, 824
    title = "Kora v4.0 Hybrid-Loop & Pure-Rust Burn / CubeCL Benchmarks"
    desc = (
        "Minimalist monograph four-panel benchmark chart for Kora v4.0 Hybrid-Loop and the pure-Rust "
        "Burn 0.22.1 plus CubeCL 0.11.4 Vulkan stack on RX 7900 XTX. Shows two-seed 1 GiB unique probe "
        "results (1.25955 vs 1.26370 Mix BPB, -0.00415 delta, -0.01050 OOD Wikipedia, 12 of 12 wins, "
        "57.5 percent smaller 4K KV cache), the 6.72x Vulkan optimization ladder from 14.5K to 97.6K tok/s "
        "(+43 percent faster than PyTorch ROCm on real 1 GiB V_Stack), and Flagship 510M-A160M scaling "
        "from 3.7K to 20.5K local Vulkan tok/s without gradient checkpointing alongside 190.5K H100 and "
        "326.8K B200 Pass 5c cloud throughput."
    )

    s = _ChartSvg("v4bench", W, H, theme, rd, title, desc)
    c = s.c
    green, blue, amber, neutral = c["green"], c["blue"], c["amber"], c["neutral"]

    # Header
    s.text(28, 40, title, 20.5, c["ink"], weight=700)
    s.pill(W - 28, 33, "15/15 VULKAN KERNELS", c["green_fill"], green, stroke=s.border, size=11.0)
    s.text(
        28,
        62,
        "RX 7900 XTX (Vulkan SPIR-V, zero PyTorch / ROCm) · Two-seed 1 GiB proof, optimization ladder & 510M scaling",
        12.2,
        c["ink2"],
    )

    # Top 4-column KPI strip
    s.kpi_strip(
        28,
        78,
        W - 56,
        90,
        [
            {
                "value": "1.2595 BPB",
                "label": "v4.0 Hybrid-Loop (2-seed)",
                "subs": [f"{MINUS}0.00419 vs v3.0 (1.2637)", f"{MINUS}17.1% vs Dense (1.5195)"],
                "accent": green,
                "val_size": 19.5,
            },
            {
                "value": f"{MINUS}0.0105 BPB",
                "label": "Held-Out Wiki OOD",
                "subs": ["1.6350 vs 1.6456 (2-seed)", "12 / 12 strict domain wins"],
                "accent": green,
                "val_size": 19.5,
            },
            {
                "value": "97.6K tok/s",
                "label": "Arena 25M Vulkan Peak",
                "subs": ["6.72x vs initial Burn port", "+43% vs PyTorch ROCm 1 GiB"],
                "accent": blue,
                "val_size": 19.5,
            },
            {
                "value": "20.5K tok/s",
                "label": "510M @ 4K (No Grad-Ckpt)",
                "subs": ["5.57x speedup · 13.80 GiB", "326.8K B200 / 190.5K H100"],
                "accent": amber,
                "val_size": 19.5,
            },
        ],
        col_widths=[246, 246, 246, 246],
    )

    # 2x2 Panel Grid
    lx, rx = 28, 528
    pw = 484
    ty, th = 184, 294
    by, bh = 494, 292

    # =========================================================================
    # PANEL A (Top-Left): Two-Seed 1 GiB Probe Progression (Seeds 4829 & 9059)
    # =========================================================================
    s.card(lx, ty, pw, th)
    s.card_header(lx, ty, pw, "Two-Seed 1 GiB Probe (600 steps, 19.66M tok)", "LOWER BPB BETTER", green)

    # Paired-seed dot-and-bar axis in [1.257, 1.266]
    px0, px1 = lx + 186, lx + pw - 96
    sx = _lin(1.257, 1.266, px0, px1)
    for tick in (1.258, 1.260, 1.262, 1.264, 1.266):
        tx = sx(tick)
        s.line(tx, ty + 54, tx, ty + 206, c["hair"], sw=1.0, dash="2 3")
        s.text(tx, ty + 220, f"{tick:.3f}", 11.0, c["ink3"], anchor="middle", mono=True)

    # Reference vertical line at v3.0 2-seed mean (1.26371)
    v30_mean = 0.5 * (1.26390 + 1.26352)
    s.line(sx(v30_mean), ty + 52, sx(v30_mean), ty + 208, neutral, sw=1.2, dash="4 3")

    seed_rows = (
        ("Kora v3.0 Control (12L)", 1.26390, 1.26352, neutral, False),
        ("v4.0 Hybrid (12L, -74% KV)", 1.26191, 1.26430, blue, False),
        ("v4.0 Hybrid-Loop (24L)", 1.25891, 1.26091, amber, False),
        ("v4.0 Hybrid-Loop (18L)", 1.25968, 1.25937, green, True),
    )
    for i, (label, s48, s90, col, is_champ) in enumerate(seed_rows):
        ym = ty + 74 + i * 36
        if is_champ:
            s.rect(lx + 10, ym - 14, pw - 20, 28, c["green_fill"], rx=6.0)
        mean_v = 0.5 * (s48 + s90)
        s.text(lx + 16, ym + 4, label, 11.2, col if is_champ else c["ink"], weight=700 if is_champ else 500)
        # Span line between the two seeds
        s.line(sx(min(s48, s90)), ym, sx(max(s48, s90)), ym, col, sw=2.6)
        s.ringed_dot(sx(s48), ym, col, c["panel"], r=4.0, hollow=False)
        s.ringed_dot(sx(s90), ym, col, c["panel"], r=4.0, hollow=True, sw=1.8)
        s.text(lx + pw - 16, ym + 4, f"{mean_v:.4f}", 11.5, col if is_champ else c["ink2"], weight=700 if is_champ else 600, anchor="end", mono=True)

    # Legend & Dense baseline callout
    s.line(lx + 16, ty + 236, lx + pw - 16, ty + 236, c["hair"], sw=1.0)
    s.ringed_dot(lx + 24, ty + 255, green, c["panel"], r=3.8, hollow=False)
    s.text(lx + 36, ty + 259, "Seed 4829", 11.0, c["ink2"])
    s.ringed_dot(lx + 118, ty + 255, green, c["panel"], r=3.8, hollow=True, sw=1.8)
    s.text(lx + 130, ty + 259, "Seed 9059", 11.0, c["ink2"])
    s.text(lx + pw - 16, ty + 259, "Dense baseline: 1.5195 BPB", 11.0, c["ink3"], anchor="end", mono=True)
    s.text(
        lx + 16,
        ty + 280,
        f"18L Hybrid-Loop seed spread: 0.00031 BPB · 0 F16 overflow retries",
        11.0,
        green,
        weight=600,
    )

    # =========================================================================
    # PANEL B (Top-Right): Two-Seed Domain Gains vs Kora v3.0 Control
    # =========================================================================
    s.card(rx, ty, pw, th)
    s.card_header(rx, ty, pw, "Two-Seed Delta vs Kora v3.0 Control", "12 / 12 WINS", green)

    dom_rows = (
        ("Held-Out Wiki OOD", -0.01054, "1.6350 vs 1.6456", True),
        ("English Web", -0.00497, "1.4692 vs 1.4742", False),
        ("Cosmopedia", -0.00437, "1.1450 vs 1.1494", False),
        ("Mix (3-Domain)", -0.00419, "1.2595 vs 1.2637", True),
        ("Production Byte-Wtd", -0.00405, "1.2071 vs 1.2112", False),
        ("Code", -0.00256, "1.0195 vs 1.0220", False),
    )
    bx0, bw_max = rx + 144, 140
    for i, (dlabel, delta, pair_txt, hi) in enumerate(dom_rows):
        ym = ty + 68 + i * 30
        if hi:
            s.rect(rx + 10, ym - 12, pw - 20, 24, c["green_fill"], rx=5.0)
        s.text(rx + 16, ym + 4, dlabel, 11.2, green if hi else c["ink"], weight=700 if hi else 500)
        s.rect(bx0, ym - 4.5, bw_max, 9, c["hair"], rx=4.5)
        w_bar = max(8.0, bw_max * min(1.0, abs(delta) / 0.0110))
        s.rect(bx0, ym - 4.5, w_bar, 9, green if hi else blue, rx=4.5)
        s.text(rx + pw - 134, ym + 4, f"{MINUS}{abs(delta):.5f}", 11.0, green if hi else blue, weight=700 if hi else 600, anchor="end", mono=True)
        s.text(rx + pw - 14, ym + 4, pair_txt, 11.0, c["ink3"], anchor="end", mono=True)

    s.line(rx + 16, ty + 244, rx + pw - 16, ty + 244, c["hair"], sw=1.0)
    s.text(
        rx + 16,
        ty + 264,
        f"4K live KV cache: 20.41 vs 48.00 MiB ({MINUS}57.5%) at 25.44M weights",
        11.2,
        green,
        weight=600,
    )
    s.text(
        rx + 16,
        ty + 281,
        "Every single domain improved on both independent seeds (4829 & 9059).",
        11.0,
        c["ink3"],
    )

    # =========================================================================
    # PANEL C (Bottom-Left): Pure-Rust Vulkan Optimization Ladder (RX 7900 XTX)
    # =========================================================================
    s.card(lx, by, pw, bh)
    s.card_header(lx, by, pw, "Arena 25M Vulkan Optimization Ladder", "6.72x SPEEDUP", blue)

    opt_rows = (
        ("Initial Burn Vulkan", 14.52, "1.00x", neutral, False),
        ("Tight MoE Tiles + F16", 33.34, "2.30x", neutral, False),
        ("10 Fused CubeCL Kernels", 72.37, "4.98x", blue, False),
        ("Wave64 CMMA FlashGQA", 84.41, "5.81x", blue, False),
        ("F16 Polar + Direct-F16 CE", 92.75, "6.39x", blue, False),
        ("Packed mHC2 + 2-Barrier Flash", 97.61, "6.72x", green, True),
    )
    obx, obw = lx + 198, 174
    for i, (olbl, ktok, mult, col, is_top) in enumerate(opt_rows):
        ym = by + 66 + i * 29
        if is_top:
            s.rect(lx + 10, ym - 11.5, pw - 20, 23, c["green_fill"], rx=5.0)
        s.text(lx + 16, ym + 4, olbl, 11.0, green if is_top else c["ink"], weight=700 if is_top else 500)
        s.rect(obx, ym - 4.5, obw, 9, c["hair"], rx=4.5)
        s.rect(obx, ym - 4.5, max(8.0, obw * (ktok / 100.0)), 9, col, rx=4.5)
        s.text(lx + pw - 16, ym + 4, f"{ktok:.1f}K ({mult})", 11.0, green if is_top else c["ink2"], weight=700 if is_top else 500, anchor="end", mono=True)

    s.line(lx + 16, by + 236, lx + pw - 16, by + 236, c["hair"], sw=1.0)
    s.text(
        lx + 16,
        by + 257,
        "Real 1 GiB V_Stack (RX 7900 XTX): 71.4–76.7K Vulkan vs 49.8K ROCm",
        11.2,
        green,
        weight=600,
    )
    s.text(
        lx + 16,
        by + 275,
        "Pure-Rust Burn / CubeCL beats PyTorch ROCm + HIP graphs by +43%.",
        11.0,
        c["ink3"],
    )

    # =========================================================================
    # PANEL D (Bottom-Right): Flagship 510M-A160M Hardware Scaling (4K Context)
    # =========================================================================
    s.card(rx, by, pw, bh)
    s.card_header(rx, by, pw, "Flagship 510M-A160M Scaling (4K Context)", "LOCAL + CLOUD", amber)

    # Sub-section 1: Local RX 7900 XTX (Pure-Rust Burn Vulkan)
    s.text(rx + 16, by + 60, "LOCAL RX 7900 XTX (24 GiB · PURE-RUST VULKAN)", 11.0, blue, weight=700, mono=True)
    loc_rows = (
        ("Initial Vulkan (Grad-Ckpt)", 3.68, "3.7K · 7.97 GiB", neutral, False),
        ("10 Kernels (No Grad-Ckpt)", 12.11, "12.1K · 14.95 GiB", blue, False),
        ("Opt 12/13 (SemGather + BSHD)", 20.49, "20.5K · 13.80 GiB", green, True),
    )
    fbx, fbw = rx + 196, 134
    for i, (flbl, ftok, ftxt, col, is_top) in enumerate(loc_rows):
        ym = by + 82 + i * 26
        if is_top:
            s.rect(rx + 10, ym - 10.5, pw - 20, 21, c["green_fill"], rx=5.0)
        s.text(rx + 16, ym + 4, flbl, 11.0, green if is_top else c["ink"], weight=700 if is_top else 500)
        s.rect(fbx, ym - 4.5, fbw, 9, c["hair"], rx=4.5)
        s.rect(fbx, ym - 4.5, max(8.0, fbw * (ftok / 22.0)), 9, col, rx=4.5)
        s.text(rx + pw - 16, ym + 4, ftxt, 11.0, green if is_top else c["ink2"], weight=700 if is_top else 500, anchor="end", mono=True)

    s.line(rx + 16, by + 156, rx + pw - 16, by + 156, c["hair"], sw=1.0)

    # Sub-section 2: Cloud Hopper & Blackwell (Pass 5c Hyper-BF16)
    s.text(rx + 16, by + 178, "CLOUD SINGLE-GPU (PASS 5c HYPER-BF16 · WSD AVG)", 11.0, amber, weight=700, mono=True)
    cld_rows = (
        ("NVIDIA H100 80GB (accum=2)", 190.5, "190.5K · 56.8 GiB", amber, False),
        ("NVIDIA B200 180GB (accum=1)", 326.8, "326.8K · 108.0 GiB", green, True),
    )
    for i, (clbl, ctok, ctxt, col, is_top) in enumerate(cld_rows):
        ym = by + 202 + i * 28
        if is_top:
            s.rect(rx + 10, ym - 11, pw - 20, 22, c["green_fill"], rx=5.0)
        s.text(rx + 16, ym + 4, clbl, 11.0, green if is_top else c["ink"], weight=700 if is_top else 500)
        s.rect(fbx, ym - 4.5, fbw, 9, c["hair"], rx=4.5)
        s.rect(fbx, ym - 4.5, max(8.0, fbw * (ctok / 340.0)), 9, col, rx=4.5)
        s.text(rx + pw - 16, ym + 4, ctxt, 11.0, green if is_top else c["ink2"], weight=700 if is_top else 500, anchor="end", mono=True)

    s.line(rx + 16, by + 246, rx + pw - 16, by + 246, c["hair"], sw=1.0)
    s.text(
        rx + 16,
        by + 266,
        "510M Hybrid DeltaNet @ 4K: 14.2K tok/s · 32.63 MiB KV (-70.9%)",
        11.1,
        blue,
        weight=600,
    )
    s.text(
        rx + 16,
        by + 282,
        "Zero grad-ckpt fits 510M @ 4K in 13.80 GiB on consumer 24 GiB GPU.",
        11.0,
        c["ink3"],
    )

    # Seamless canvas footer
    s.text(
        28,
        H - 18,
        "Verified kora_rs_burn gates: 287/287 CPU tests, 4/4 PyTorch CPU parity (0.000e0 loss diff), 15/15 Vulkan kernels, 0 overflows.",
        11.0,
        c["ink3"],
    )
    return s.render()


# ---------------------------------------------------------------------------
# 3. 1 GiB Unique Chinchilla Tournament & Flagship 510M Cloud Qualification
# ---------------------------------------------------------------------------


def build_chinchilla_1gib_tournament(theme: str, rd=None) -> str:
    """Build minimalist monograph 4-panel chart for the 1 GiB B200 Chinchilla tournament & 510M Pass 5c."""
    rd = _get_rd(rd)
    W, H = 1040, 824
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
    green, blue, amber, red, neutral = c["green"], c["blue"], c["amber"], c["red"], c["neutral"]

    # Header
    s.text(28, 40, title, 20.5, c["ink"], weight=700)
    s.pill(W - 28, 33, "19.32 TOK / ACTIVE", c["blue_fill"], blue, stroke=s.border, size=11.0)
    s.text(
        28,
        62,
        "263.4M unique tokens on NVIDIA B200 (25.43M / A13.63M) · Flagship 510M-A160M Pass 5c on H100 & B200",
        12.2,
        c["ink2"],
    )

    # Top 4-column KPI strip
    s.kpi_strip(
        28,
        78,
        W - 56,
        90,
        [
            {
                "value": "0.94445 BPB",
                "label": "Full GrandStack (B200)",
                "subs": [f"{MINUS}0.00286 vs Base (p = 1.000)", "Leads all 12/12 checkpoints"],
                "accent": green,
                "val_size": 19.5,
            },
            {
                "value": "11 / 11 Wins",
                "label": "Zero-Cost + Bilinear Copy",
                "subs": [f"0.94568 ({MINUS}0.00163, 0 extra wt)", "75.8% OOD Wiki doc wins"],
                "accent": green,
                "val_size": 19.5,
            },
            {
                "value": "326.8K tok/s",
                "label": "510M B200 Pass 5c WSD",
                "subs": ["6.55x speedup · accum = 1", f"108.0 GiB VRAM ({MINUS}34.0 GiB)"],
                "accent": blue,
                "val_size": 19.5,
            },
            {
                "value": "190.5K tok/s",
                "label": "510M H100 Pass 5c WSD",
                "subs": ["3.82x speedup · 56.8 GiB", "Stage 4 RLVR: 0 / 7,824 flips"],
                "accent": amber,
                "val_size": 19.5,
            },
        ],
        col_widths=[246, 246, 246, 246],
    )

    lx, rx = 28, 528
    pw = 484
    ty, th = 184, 294
    by, bh = 494, 292

    # =========================================================================
    # PANEL A (Top-Left): 1 GiB Unique Tournament Mix BPB (263.4M tok, B200)
    # =========================================================================
    s.card(lx, ty, pw, th)
    s.card_header(lx, ty, pw, "1 GiB Unique Tournament (263.4M tok)", "LOWER BPB BETTER", green)

    # Focused axis [0.9435, 0.9495] so the saturated-horizon ordering is sharp;
    # capacity-bound LoopCore (0.96246) renders as a full-width clipped red bar.
    ax0, ax1 = lx + 174, lx + pw - 148
    sx_a = _lin(0.9435, 0.9495, ax0, ax1)
    for tick in (0.944, 0.946, 0.948):
        tx = sx_a(tick)
        s.line(tx, ty + 52, tx, ty + 216, c["hair"], sw=1.0, dash="2 3")
        s.text(tx, ty + 230, f"{tick:.3f}", 11.0, c["ink3"], anchor="middle", mono=True)
    # Baseline reference dashed vertical at 0.94731
    s.line(sx_a(0.94731), ty + 50, sx_a(0.94731), ty + 218, neutral, sw=1.2, dash="4 3")

    arm_rows = (
        ("Full GrandStack (raw)", 0.94445, f"{MINUS}0.00286", green, True, False),
        ("Zero-Cost + Bilinear", 0.94568, f"{MINUS}0.00163", blue, True, False),
        ("Kora v2.7 Baseline", 0.94731, "baseline", neutral, False, False),
        ("With Pointer HeadMuon", 0.94783, "+0.00052", red, False, False),
        ("LoopCore 2x (-33% wt)", 0.96246, "+0.01515", red, False, True),
    )
    for i, (albl, bpb, dtxt, col, is_win, clipped) in enumerate(arm_rows):
        ym = ty + 70 + i * 32
        if i == 0:
            s.rect(lx + 10, ym - 13, pw - 20, 26, c["green_fill"], rx=5.0)
        s.text(lx + 16, ym + 4, albl, 11.0, col if (i == 0 or clipped) else c["ink"], weight=700 if is_win else 500)
        s.rect(ax0, ym - 5, ax1 - ax0, 10, c["hair"], rx=5.0)
        bar_end = ax1 if clipped else max(ax0 + 8.0, sx_a(bpb))
        s.rect(ax0, ym - 5, bar_end - ax0, 10, col, rx=5.0)
        if clipped:
            # Crisp double-slash break mark across the clipped right end (zero text-on-bar contrast issue)
            for dx_cut in (-13.0, -7.0):
                s.line(ax1 + dx_cut - 2.0, ym + 5.5, ax1 + dx_cut + 2.5, ym - 5.5, c["panel"], sw=2.0)
        val_str = f"{bpb:.5f} ({dtxt})" if dtxt != "baseline" else f"{bpb:.5f} (base)"
        s.text(lx + pw - 14, ym + 4, val_str, 11.0, col if (is_win or clipped or dtxt.startswith("+")) else c["ink2"],
               weight=700 if is_win else 500, anchor="end", mono=True)

    s.line(lx + 16, ty + 244, lx + pw - 16, ty + 244, c["hair"], sw=1.0)
    s.text(
        lx + 16,
        ty + 264,
        "Dropping Pointer HeadMuon removes saturation regression (p = 1.000).",
        11.0,
        green,
        weight=600,
    )
    s.text(
        lx + 16,
        ty + 281,
        "LoopCore 2x (-33% stored) is capacity-bound at 23.82 tok/active.",
        11.0,
        c["ink3"],
    )

    # =========================================================================
    # PANEL B (Top-Right): 11/11 Sweep (Zero-Cost + Bilinear Copy vs Base)
    # =========================================================================
    s.card(rx, ty, pw, th)
    s.card_header(rx, ty, pw, "11/11 Sweep: Zero-Cost + Bilinear Copy", "ZERO EXTRA COST", green)

    sweep_rows = (
        ("HumanEval Ref BPB", -0.01486, "0.7733 vs 0.7881", 1.89, True),
        ("OOD Wiki (75.8%)", -0.00334, "1.4000 vs 1.4034", 0.24, True),
        ("Cosmopedia BPB", -0.00324, "0.8075 vs 0.8107", 0.40, False),
        ("Repeat-Rare BPB", -0.00217, "0.6508 vs 0.6530", 0.33, True),
        ("Code BPB", -0.00174, "0.6712 vs 0.6729", 0.26, False),
        ("Mix BPB (p = 1.000)", -0.00163, "0.9457 vs 0.9473", 0.17, True),
    )
    sbx, sbw = rx + 148, 134
    for i, (slbl, dval, pair_s, rel_pct, hi) in enumerate(sweep_rows):
        ym = ty + 68 + i * 29
        if hi and slbl.startswith(("OOD", "Mix")):
            s.rect(rx + 10, ym - 11.5, pw - 20, 23, c["green_fill"], rx=5.0)
        s.text(rx + 16, ym + 4, slbl, 11.0, green if hi else c["ink"], weight=700 if hi else 500)
        s.rect(sbx, ym - 4.5, sbw, 9, c["hair"], rx=4.5)
        w_bar = max(10.0, sbw * min(1.0, rel_pct / 1.95))
        s.rect(sbx, ym - 4.5, w_bar, 9, green if hi else blue, rx=4.5)
        s.text(rx + pw - 134, ym + 4, f"{MINUS}{abs(dval):.5f}", 11.0, green if hi else blue,
               weight=700 if hi else 600, anchor="end", mono=True)
        s.text(rx + pw - 14, ym + 4, pair_s, 11.0, c["ink3"], anchor="end", mono=True)

    s.line(rx + 16, ty + 244, rx + pw - 16, ty + 244, c["hair"], sw=1.0)
    s.text(
        rx + 16,
        ty + 264,
        "ARC-Easy +1.73 pp (37.58%) · HellaSwag +0.11 pp · LAMBADA 17.64%",
        11.0,
        green,
        weight=600,
    )
    s.text(
        rx + 16,
        ty + 281,
        "SemBank active keys: 63.93 / 64 (GrandStack 64.00 / 64) · Δ = 0 KV",
        11.0,
        c["ink3"],
    )

    # =========================================================================
    # PANEL C (Bottom-Left): Flagship 510M-A160M Pass 5c Cloud Speed
    # =========================================================================
    s.card(lx, by, pw, bh)
    s.card_header(lx, by, pw, "Flagship 510M-A160M Pass 5c (1K–4K)", "CUDA GRAPHS ON", blue)

    cbx, cbw = lx + 174, 178
    # B200 group
    s.text(lx + 16, by + 60, "NVIDIA B200 180GB (accum = 1 · 108.0 GiB VRAM)", 11.0, green, weight=700, mono=True)
    b200_rows = (
        ("1K context (WSD phase 1)", 346.2, green),
        ("2K context (WSD phase 2)", 312.5, green),
        ("4K context (WSD phase 3)", 299.7, blue),
    )
    for i, (clbl, ctok, col) in enumerate(b200_rows):
        ym = by + 80 + i * 22
        s.text(lx + 16, ym + 4, clbl, 11.0, c["ink2"])
        s.rect(cbx, ym - 4.5, cbw, 9, c["hair"], rx=4.5)
        s.rect(cbx, ym - 4.5, cbw * (ctok / 360.0), 9, col, rx=4.5)
        s.text(lx + pw - 16, ym + 4, f"{ctok:.1f}K tok/s", 11.0, col, weight=700, anchor="end", mono=True)

    s.line(lx + 16, by + 144, lx + pw - 16, by + 144, c["hair"], sw=1.0)

    # H100 group + Baseline
    s.text(lx + 16, by + 164, "NVIDIA H100 80GB (accum = 2 · 56.8 GiB) & BASELINE", 11.0, amber, weight=700, mono=True)
    h100_rows = (
        ("H100 1K / 2K / 4K WSD", 190.5, "190.5K (3.82x)", amber, True),
        ("H100 4K context peak", 178.7, "178.7K tok/s", blue, False),
        ("Initial eager baseline", 49.9, "49.9K (1.00x)", neutral, False),
    )
    for i, (clbl, ctok, ctxt, col, bold) in enumerate(h100_rows):
        ym = by + 184 + i * 22
        s.text(lx + 16, ym + 4, clbl, 11.0, c["ink"] if bold else c["ink2"], weight=600 if bold else 400)
        s.rect(cbx, ym - 4.5, cbw, 9, c["hair"], rx=4.5)
        s.rect(cbx, ym - 4.5, max(8.0, cbw * (ctok / 360.0)), 9, col, rx=4.5)
        s.text(lx + pw - 16, ym + 4, ctxt, 11.0, col if bold else c["ink2"], weight=700 if bold else 500, anchor="end", mono=True)

    s.line(lx + 16, by + 246, lx + pw - 16, by + 246, c["hair"], sw=1.0)
    s.text(
        lx + 16,
        by + 265,
        "B200 WSD avg: 326.8K tok/s (6.55x) · 131,072 tok/step · BF16 shadow",
        11.0,
        green,
        weight=600,
    )
    s.text(
        lx + 16,
        by + 281,
        "Step-14 loss parity: 11.49734 B200 / 11.49684 H100 vs 11.4981 ref.",
        11.0,
        c["ink3"],
    )

    # =========================================================================
    # PANEL D (Bottom-Right): Live H100 Post-Training & Seccomp Qualification
    # =========================================================================
    s.card(rx, by, pw, bh)
    s.card_header(rx, by, pw, "Live H100 Post-Training & Sandbox", "510M-A160M", amber)

    stages = (
        (
            "Stage 2 · KoraFlash MTP Drafter",
            "PASS",
            "Init & resume verified · 61/96 rollout tokens accepted live",
            blue,
            c["blue_fill"],
        ),
        (
            "Stage 3 · SFT Bit-Exact Resume",
            "EXACT",
            "Reload loss 5.78502 / 5.87123 identical across checkpoint",
            green,
            c["green_fill"],
        ),
        (
            "Stage 4 · Dr.GRPO RLVR (IEEE FP32)",
            "0 FLIPS",
            "0 / 7,824 MoE flips · 5.25e-6 max logp diff · 13.46 GiB",
            green,
            c["green_fill"],
        ),
        (
            "Linux libseccomp2 Code Sandbox",
            "5 / 5",
            "HumanEval/129 & MBPP/367 pass; hostile import os rejected",
            amber,
            c["amber_fill"],
        ),
    )
    for i, (st_title, st_badge, st_desc, acc, fill_bg) in enumerate(stages):
        sy0 = by + 52 + i * 47
        s.rect(rx + 14, sy0, pw - 28, 40, fill_bg, stroke=s.border, sw=1.0, rx=7.0)
        s.text(rx + 24, sy0 + 16, st_title, 11.5, acc, weight=700)
        s.text(rx + pw - 24, sy0 + 16, st_badge, 11.0, acc, weight=700, anchor="end", mono=True)
        s.text(rx + 24, sy0 + 33, st_desc, 11.0, c["ink2"])

    s.line(rx + 16, by + 246, rx + pw - 16, by + 246, c["hair"], sw=1.0)
    s.text(
        rx + 16,
        by + 265,
        "CPU audits: 35/35 pretrain + 9/9 post-train PASS · zero extra KV",
        11.0,
        green,
        weight=600,
    )
    s.text(
        rx + 16,
        by + 281,
        "Hardware qualification complete; full 10B–45B pretraining pending.",
        11.0,
        c["ink3"],
    )

    # Seamless canvas footer
    s.text(
        28,
        H - 18,
        "1 GiB arms: 25,427,085 stored / 13,630,605 active (direct layout, seed 4829, 0 doc repeats). Flagship 510M: 510.42M stored / 160.06M active.",
        11.0,
        c["ink3"],
    )
    return s.render()
