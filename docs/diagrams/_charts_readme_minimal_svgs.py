"""Minimalist GitHub-neutral monograph chart builders for Kora's README figures.

Exports:
    build_vs_transformer(theme: str, rd=None) -> str
    build_v30_benchmarks(theme: str, rd=None) -> str
    build_v27_benchmarks(theme: str, rd=None) -> str
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

SANS = '-apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif'
MONO = "'JetBrains Mono', 'Cascadia Mono', 'SF Mono', Menlo, Consolas, ui-monospace, monospace"
MINUS = "\u2212"


def _get_rd(rd):
    """Lazily import render_diagrams to avoid top-level circular imports."""
    if rd is not None:
        return rd
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import render_diagrams as _rd
    return _rd


def _num(v: float) -> str:
    out = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if out in ("-0", "") else out


def _lin(d0: float, d1: float, r0: float, r1: float):
    k = (r1 - r0) / (d1 - d0)
    return lambda v: r0 + (v - d0) * k


def _border(theme: str) -> str:
    return "#262C36" if theme == "dark" else "#D0D7DE"


class _ChartSvg:
    """Lightweight SVG builder enforcing seamless canvas and rd.text_ink() contrast."""

    def __init__(self, key: str, width: int, height: int, theme: str, rd, title: str, desc: str):
        self.key = key
        self.w = width
        self.h = height
        self.theme = theme
        self.rd = rd
        self.c = rd.THEMES[theme]
        self.border = _border(theme)
        self.title = title
        self.desc = desc
        self.items: list[str] = []
        self.clips: list[str] = []

    def clip(self, x: float, y: float, w: float, h: float) -> str:
        cid = f"{self.key}-c{len(self.clips)}"
        self.clips.append(
            f'<clipPath id="{cid}"><rect x="{_num(x)}" y="{_num(y)}" width="{_num(w)}" height="{_num(h)}"/></clipPath>'
        )
        return cid

    def rect(self, x, y, w, h, fill, stroke=None, sw=1.0, rx=0.0, dash=None, fill_opacity=None, stroke_opacity=None):
        a = f'<rect x="{_num(x)}" y="{_num(y)}" width="{_num(w)}" height="{_num(h)}"'
        if rx:
            a += f' rx="{_num(rx)}"'
        a += f' fill="{fill}"'
        if fill_opacity is not None:
            a += f' fill-opacity="{_num(fill_opacity)}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{_num(sw)}"'
            if stroke_opacity is not None:
                a += f' stroke-opacity="{_num(stroke_opacity)}"'
            if dash:
                a += f' stroke-dasharray="{dash}"'
        self.items.append(a + "/>")

    def line(self, x1, y1, x2, y2, stroke, sw=1.0, dash=None, opacity=None, cap=None):
        a = (
            f'<line x1="{_num(x1)}" y1="{_num(y1)}" x2="{_num(x2)}" y2="{_num(y2)}" '
            f'stroke="{stroke}" stroke-width="{_num(sw)}"'
        )
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            a += f' stroke-opacity="{_num(opacity)}"'
        if cap:
            a += f' stroke-linecap="{cap}"'
        self.items.append(a + "/>")

    def path(self, pts, color, sw=1.6, dash=None, join="round", cap="round", clip=None, opacity=None):
        d = "M" + " L".join(f"{_num(x)},{_num(y)}" for x, y in pts)
        a = f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{_num(sw)}"'
        if join:
            a += f' stroke-linejoin="{join}"'
        if cap:
            a += f' stroke-linecap="{cap}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            a += f' stroke-opacity="{_num(opacity)}"'
        if clip:
            a += f' clip-path="url(#{clip})"'
        self.items.append(a + "/>")

    def circle(self, cx, cy, r, fill, stroke=None, sw=1.0):
        a = f'<circle cx="{_num(cx)}" cy="{_num(cy)}" r="{_num(r)}" fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{_num(sw)}"'
        self.items.append(a + "/>")

    def ringed_dot(self, cx, cy, fill, surface, r=4.4, hollow=False, sw=1.8):
        self.circle(cx, cy, r + 1.8, surface)
        if hollow:
            self.circle(cx, cy, r, surface, stroke=fill, sw=sw)
        else:
            self.circle(cx, cy, r, fill)

    def text(self, x, y, s, size, fill, weight=400, anchor="start", mono=False, tabular=False):
        """Emit text with guaranteed >= 11px size and rd.text_ink() contrast mapping."""
        ink = self.rd.text_ink(self.c, fill)
        sz = max(11.0, float(size))
        cls = "m" if mono else ("n" if tabular else None)
        a = f'<text x="{_num(x)}" y="{_num(y)}" font-size="{_num(sz)}" fill="{ink}"'
        if weight != 400:
            a += f' font-weight="{weight}"'
        if anchor != "start":
            a += f' text-anchor="{anchor}"'
        if cls:
            a += f' class="{cls}"'
        self.items.append(f"{a}>{escape(s)}</text>")

    def card(self, x, y, w, h, rx=12.0):
        self.rect(x, y, w, h, self.c["panel"], stroke=self.border, sw=1.0, rx=rx)

    def card_header(self, x, y, w, title, meta=None, meta_fill=None):
        self.text(x + 18, y + 27, title, 14.0, self.c["ink"], weight=600)
        if meta:
            self.text(x + w - 18, y + 26, meta, 11.0, meta_fill or self.c["ink3"], weight=500, anchor="end", mono=True)
        self.line(x + 16, y + 40, x + w - 16, y + 40, self.c["hair"], sw=1.0)

    def pill(self, x_right, y_mid, label, fill, ink, stroke=None, size=11.0):
        """Minimalist hairline pill badge anchored by its right edge."""
        # Conservative monospace pill width so glyphs never kiss the rounded edge.
        w = max(self.rd.text_width(label, size, 600), len(label) * size * 0.62) + 18
        h = 22.0
        self.rect(x_right - w, y_mid - h / 2, w, h, fill, stroke=stroke, sw=1.0 if stroke else 0.0, rx=11.0)
        self.text(x_right - w / 2, y_mid + 3.8, label, size, ink, weight=600, anchor="middle", mono=True)
        return w

    def legend_strip(self, x, y, items, gap=16.0):
        """Draw a horizontal inline color key with rounded swatches and non-overlapping 11px labels."""
        cur_x = float(x)
        for col, lbl in items:
            self.rect(cur_x, y - 6.8, 10.0, 6.0, col, rx=3.0)
            self.text(cur_x + 15.0, y, lbl, 11.0, self.c["ink2"])
            w = max(self.rd.text_width(lbl, 11.0, 400), len(lbl) * 11.0 * 0.62)
            cur_x += 15.0 + w + gap
        return cur_x - gap

    def kpi_strip(self, x, y, w, h, items, col_widths=None):
        """Single seamless hairline KPI strip with vertical dividers (no neon stripes)."""
        self.card(x, y, w, h, rx=12.0)
        n = len(items)
        widths = list(col_widths) if col_widths else [w / n] * n
        cur_x = x
        for i, item in enumerate(items):
            cw = widths[i]
            if i > 0:
                self.line(cur_x, y + 14, cur_x, y + h - 14, self.c["hair"], sw=1.0)
            val = item["value"]
            label = item["label"]
            subs = item["subs"]
            accent = item["accent"]
            val_size = item.get("val_size", 20.5)
            pad = 16
            if len(subs) == 1:
                self.text(cur_x + pad, y + 32, val, val_size, accent, weight=700, mono=True)
                self.text(cur_x + pad, y + 53, label, 12.0, self.c["ink"], weight=600)
                self.text(cur_x + pad, y + 71, subs[0], 11.0, self.c["ink3"], tabular=True)
            else:
                self.text(cur_x + pad, y + 31, val, val_size, accent, weight=700, mono=True)
                self.text(cur_x + pad, y + 50, label, 11.5, self.c["ink"], weight=600)
                self.text(cur_x + pad, y + 67, subs[0], 11.0, self.c["ink2"], tabular=True)
                self.text(cur_x + pad, y + 83, subs[1], 11.0, self.c["ink3"], tabular=True)
            cur_x += cw

    def render(self) -> str:
        head = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="{self.key}-t {self.key}-d">',
            f'<title id="{self.key}-t">{escape(self.title)}</title>',
            f'<desc id="{self.key}-d">{escape(self.desc)}</desc>',
            "<defs>",
            f"<style>text{{font-family:{SANS}}}.m{{font-family:{MONO};font-variant-numeric:tabular-nums}}"
            f".n{{font-variant-numeric:tabular-nums}}</style>",
            *self.clips,
            "</defs>",
            f'<rect x="0" y="0" width="{self.w}" height="{self.h}" fill="{self.c["canvas"]}"/>',
        ]
        return "\n".join(head + self.items + ["</svg>"]) + "\n"


# ---------------------------------------------------------------------------
# 1. Kora vs Standard Transformer (Two Separate Controlled Arenas)
# ---------------------------------------------------------------------------


def build_vs_transformer(theme: str, rd=None) -> str:
    """Build minimalist monograph Kora vs Standard Transformer figure across all three arenas."""
    rd = _get_rd(rd)
    W, H = 1040, 954
    t0_rx = rd.V27_LADDER["T0"]
    v30_48, v30_90 = rd.V30_REP["V30E"]
    t0_g4 = rd.SUMMARY["T0"]
    e1_g4 = rd.SUMMARY["E1"]
    e4_g4 = rd.SUMMARY["E4"]
    w_won, w_tot = rd.V30_DOMAINS["wiki_wins"]

    # Verified 1 GiB unique Burn/CubeCL Vulkan 2-seed records (benchmarks/kora_rs_burn_v50_report/comparison.md)
    v4_dense_mix = 1.519499
    v4_v30_mix = 0.5 * (1.263903 + 1.263519)
    v4_loop_mix = 0.5 * (1.259680 + 1.259371)
    v5_lean_mix = 0.5 * (1.256423 + 1.257889)

    title = "Kora vs Standard Transformer"
    desc = (
        "Minimalist monograph comparison of Kora against a Standard Transformer across three separate "
        "controlled arenas: top band shows the latest 1 GiB unique Burn/CubeCL Vulkan two-seed arena "
        "(19.66M tokens on RX 7900 XTX) where Kora v5.0 Lean-A reaches 1.2572 vs 1.5195 Mix BPB "
        "(-17.27 percent, Code -28.3 percent, OOD Wiki -21.9 percent, 82.5 percent smaller 4K KV cache "
        "via 3:1 Kimi KDA plus two Shared Global KV banks); "
        "bottom-left shows the 65.83M-token RX 7900 XTX evolution from Transformer (1.1066) to Kora v3.0-E "
        "(0.9765, -11.75 percent); bottom-right shows the 131.8M-token G4 Blackwell matched 60.31M-active "
        "ladder from 1.0377 to 0.9338 (-10.01 percent) and six evaluation domains."
    )
    s = _ChartSvg("vs", W, H, theme, rd, title, desc)
    c = s.c
    green, blue, amber, neutral = c["green"], c["blue"], c["amber"], c["neutral"]

    # Header directly on seamless canvas
    s.text(28, 42, title, 21.5, c["ink"], weight=700)
    s.pill(W - 28, 35, "LOWER BPB IS BETTER", c["panel"], c["ink3"], stroke=s.border, size=11.0)
    s.text(
        28,
        64,
        "Compare only within each arena (different token budgets produce different raw BPB scales).",
        12.5,
        c["ink2"],
    )
    s.legend_strip(
        28,
        86,
        (
            (c["series"]["T0"], "Transformer baseline"),
            (blue, "Kora milestone / Joint-MTP lead"),
            (green, "Best Kora / No-MTP lead"),
            (amber, "Early v2.5 milestone"),
        ),
        gap=18.0,
    )

    # Top 5-metric unified hairline KPI strip
    kpi_items = [
        {
            "value": f"{rd.signed(rd.change(v5_lean_mix, v4_dense_mix), 2)}%",
            "label": "Kora v5.0 vs Transf.",
            "subs": (f"{v4_dense_mix:.4f} \u2192 {v5_lean_mix:.4f} \u00b7 1 GiB RX",),
            "accent": green,
        },
        {
            "value": f"{rd.signed(rd.change(v30_90, t0_rx), 2)}%",
            "label": "Kora v3.0-E vs Transf.",
            "subs": (f"{t0_rx:.4f} \u2192 {v30_90:.4f} \u00b7 65.83M RX",),
            "accent": green,
        },
        {
            "value": f"{rd.signed(rd.change(e1_g4['mix'], t0_g4['mix']), 2)}%",
            "label": "Kora v2.0 vs Transf.",
            "subs": (f"{t0_g4['mix']:.4f} \u2192 {e1_g4['mix']:.4f} \u00b7 131.8M G4",),
            "accent": blue,
        },
        {
            "value": f"{MINUS}82.5%",
            "label": "Live 4K KV Cache (v5.0)",
            "subs": (f"48.0 \u2192 8.41 MiB (2 shared)",),
            "accent": c["ink"],
        },
        {
            "value": f"{rd.signed(rd.change(e1_g4['flops'], t0_g4['flops']), 1)}%",
            "label": "Active FLOPs / tok",
            "subs": (f"{t0_g4['flops'] / 1e6:.1f}M \u2192 {e1_g4['flops'] / 1e6:.1f}M \u00b7 0 cost v3.0",),
            "accent": c["ink"],
        },
    ]
    s.kpi_strip(28, 102, 984, 86, kpi_items, col_widths=(194, 194, 194, 202, 200))

    # ======================================================================
    # Top Full-Width Band: Latest 1 GiB Unique Arena (Kora v5.0 Iso-Lean-A)
    # ======================================================================
    tx, ty, tw, th = 28, 204, 984, 220
    s.card(tx, ty, tw, th)
    s.card_header(
        tx,
        ty,
        tw,
        "Arena 1 \u00b7 19.7M tok (1 GiB probe): Kora v5.0 Lean-A vs Transformer",
        "2-seed \u00b7 RX 7900 XTX Vulkan",
        meta_fill=green,
    )

    # Left half: Lollipop progression (x = 28..512)
    vlw = 484
    s.text(tx + 18, ty + 60, "Model (10.1M Dense vs 13.7M Active)", 11.0, c["ink3"], weight=600, mono=True)
    s.text(tx + vlw - 88, ty + 60, "Mix BPB", 11.0, c["ink3"], weight=600, anchor="end", mono=True)
    s.text(tx + vlw - 18, ty + 60, "vs Base", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    vg0, vg1 = tx + 218, tx + 338
    sx_v4 = _lin(1.23, 1.56, vg0, vg1)
    vg_top, vg_bot = ty + 68, ty + 182
    for gv in (1.25, 1.35, 1.45, 1.55):
        gx = sx_v4(gv)
        s.line(gx, vg_top, gx, vg_bot, c["hair"], sw=1.0)
        s.text(gx, vg_bot + 16, f"{gv:.2f}", 11.0, c["ink3"], anchor="middle", mono=True)
    x_ref_v4 = sx_v4(v4_dense_mix)

    # Highlight v5.0 Iso-Param Lean-A champion row before reference line
    s.rect(tx + 10, ty + 150, vlw - 20, 26, c["green_fill"], stroke=green, sw=1.0, rx=6.0, stroke_opacity=0.55)
    s.line(x_ref_v4, vg_top, x_ref_v4, vg_bot, c["axis"], sw=1.25)

    v4_rows = (
        ("Standard Transformer (12L)", v4_dense_mix, "base", c["series"]["T0"], False, c["panel"]),
        ("Kora v3.0 V_Stack (12L)", v4_v30_mix, f"{rd.signed(rd.change(v4_v30_mix, v4_dense_mix), 2)}%", blue, False, c["panel"]),
        ("Kora v4.0 Hybrid-Loop (18L)", v4_loop_mix, f"{rd.signed(rd.change(v4_loop_mix, v4_dense_mix), 2)}%", blue, False, c["panel"]),
        ("Kora v5.0 Lean-A (18L KDA)", v5_lean_mix, f"{rd.signed(rd.change(v5_lean_mix, v4_dense_mix), 2)}%", green, True, c["green_fill"]),
    )
    for i, (lbl, val, pct, col, is_champ, surf) in enumerate(v4_rows):
        ry = ty + 82 + i * 27
        s.text(tx + 18, ry + 4, lbl, 11.5, green if is_champ else (c["ink"] if i == 0 else c["ink2"]), weight=700 if is_champ else 400)
        if i > 0:
            s.line(sx_v4(val), ry, x_ref_v4, ry, col, sw=2.0 if is_champ else 1.5)
        s.ringed_dot(sx_v4(val), ry, col, surf, r=4.4 if is_champ else 3.9)
        s.text(tx + vlw - 88, ry + 4, f"{val:.4f}", 11.5, green if is_champ else c["ink2"], weight=700 if is_champ else 400, anchor="end", mono=True)
        s.text(tx + vlw - 18, ry + 4, pct, 11.5, green if is_champ else (c["ink3"] if i == 0 else blue), weight=700 if is_champ else 500, anchor="end", mono=True)

    # Vertical hairline divider between left & right halves of top band
    s.line(tx + 500, ty + 52, tx + 500, ty + th - 14, c["hair"], sw=1.0)

    # Right half: Domain gains of Kora v5.0 Lean-A vs Standard Transformer (x = 528..1012)
    vrx, vrw = 528, 484
    s.text(vrx + 18, ty + 60, "v5.0 Lean-A vs Transformer", 11.0, c["ink3"], weight=600, mono=True)
    s.text(vrx + vrw - 18, ty + 60, "v5.0 BPB \u00b7 \u0394%", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    v4_doms = (
        ("Code", 1.01468, 1.41578, green, True),
        ("Held-Out Wiki OOD", 1.63038, 2.08660, green, True),
        ("Overall Mix (2-seed)", 1.25716, 1.51950, green, True),
        ("Cosmopedia", 1.14339, 1.34867, green, False),
        ("English Web", 1.46771, 1.69100, green, False),
    )
    vbx0, vbw_max = vrx + 166, 164
    for i, (dlabel, v_val, base_val, col, emph) in enumerate(v4_doms):
        y = ty + 81 + i * 22.5
        pct = rd.change(v_val, base_val)
        s.text(vrx + 18, y + 3.5, dlabel, 11.2, green if emph else c["ink"], weight=600 if emph else 400)
        s.rect(vbx0, y - 4, vbw_max, 8, c["hair"], rx=4.0)
        s.rect(vbx0, y - 4, max(8.0, vbw_max * min(1.0, abs(pct) / 30.0)), 8, col, rx=4.0)
        s.text(vrx + vrw - 80, y + 3.5, f"{v_val:.4f}", 11.0, c["ink2"], anchor="end", mono=True)
        s.text(vrx + vrw - 18, y + 3.5, f"{rd.signed(pct, 1)}%", 11.2, col, weight=700 if emph else 600, anchor="end", mono=True)

    s.line(vrx + 16, ty + 186, vrx + vrw - 16, ty + 186, c["hair"], sw=1.0)
    s.text(
        vrx + 18,
        ty + 206,
        f"Sweeps v3.0 10/10 ({MINUS}0.0152 OOD Wiki) \u00b7 8.41 MiB 4K KV ({MINUS}82.5%)",
        11.0,
        green,
        weight=600,
        mono=True,
    )

    # ======================================================================
    # Bottom-Left Panel: 65.83M RX 7900 XTX Evolution to Kora v3.0-E
    # ======================================================================
    lx, ly, lw, lh = 28, 440, 484, 476
    s.card(lx, ly, lw, lh)
    s.card_header(lx, ly, lw, "Arena 2 \u00b7 65.8M tok (RX 7900 XTX)", "Evolution to v3.0-E")

    s.text(lx + 18, ly + 60, "Milestone", 11.0, c["ink3"], weight=600, mono=True)
    s.text(lx + lw - 92, ly + 60, "Mix BPB", 11.0, c["ink3"], weight=600, anchor="end", mono=True)
    s.text(lx + lw - 18, ly + 60, "vs Base", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    gx0, gx1 = lx + 178, lx + 336
    sx_l = _lin(0.950, 1.116, gx0, gx1)
    g_top, g_bot = ly + 72, ly + 356
    for gv in (0.95, 1.00, 1.05, 1.10):
        gx = sx_l(gv)
        s.line(gx, g_top, gx, g_bot, c["hair"], sw=1.0)
        s.text(gx, g_bot + 16, f"{gv:.2f}", 11.0, c["ink3"], anchor="middle", mono=True)
    x_ref_l = sx_l(t0_rx)

    # Kora v3.0-E highlighted two-seed band (drawn before reference line so anchor stays continuous)
    v30_top = ly + 292
    s.rect(lx + 10, v30_top, lw - 20, 58, c["green_fill"], stroke=green, sw=1.0, rx=8.0, stroke_opacity=0.55)
    s.line(x_ref_l, g_top, x_ref_l, g_bot, c["axis"], sw=1.25)

    rx_rows = (
        ("Standard Transformer", rd.V27_LADDER["T0"], "base", c["series"]["T0"], False),
        ("+ Kora optimizer", rd.V27_LADDER["T0_Opt"], f"{rd.signed(rd.change(rd.V27_LADDER['T0_Opt'], t0_rx), 2)}%", c["series"]["C5"], False),
        ("Frozen Kora v2.0", rd.V27_LADDER["V2"], f"{rd.signed(rd.change(rd.V27_LADDER['V2'], t0_rx), 2)}%", c["series"]["D4"], False),
        ("Kora v2.5", rd.V27_LADDER["V25"], f"{rd.signed(rd.change(rd.V27_LADDER['V25'], t0_rx), 2)}%", amber, False),
        ("Kora v2.6", rd.V27_LADDER["V26"], f"{rd.signed(rd.change(rd.V27_LADDER['V26'], t0_rx), 2)}%", blue, False),
        ("Kora v2.7", rd.V27_LADDER["V27"], f"{rd.signed(rd.change(rd.V27_LADDER['V27'], t0_rx), 2)}%", green, False),
    )
    for i, (lbl, val, pct, col, _) in enumerate(rx_rows):
        ry = ly + 88 + i * 35
        s.text(lx + 18, ry + 4, lbl, 12.0, c["ink"] if i in (0, 5) else c["ink2"], weight=600 if i == 5 else 400)
        if i > 0:
            s.line(sx_l(val), ry, x_ref_l, ry, col, sw=1.7)
        s.ringed_dot(sx_l(val), ry, col, c["panel"], r=4.3)
        s.text(lx + lw - 92, ry + 4, f"{val:.4f}", 11.5, c["ink"] if i == 5 else c["ink2"], weight=600 if i == 5 else 400, anchor="end", mono=True)
        s.text(lx + lw - 18, ry + 4, pct, 11.5, c["ink3"] if i == 0 else (green if i == 5 else c["ink2"]), weight=600 if i == 5 else 400, anchor="end", mono=True)

    # Seed 4829 row
    y48 = v30_top + 19
    s.text(lx + 18, y48 + 4, "Kora v3.0-E \u00b7 s4829", 11.5, green, weight=600)
    s.line(sx_l(v30_48), y48, x_ref_l, y48, green, sw=1.5, dash="3 2.5")
    s.ringed_dot(sx_l(v30_48), y48, green, c["green_fill"], r=4.1, hollow=True, sw=1.7)
    s.text(lx + lw - 92, y48 + 4, f"{v30_48:.4f}", 11.5, c["ink"], weight=600, anchor="end", mono=True)
    s.text(lx + lw - 18, y48 + 4, f"{rd.signed(rd.change(v30_48, t0_rx), 2)}%", 11.5, green, weight=600, anchor="end", mono=True)
    # Seed 9059 row
    y90 = v30_top + 42
    s.text(lx + 18, y90 + 4, "Kora v3.0-E \u00b7 s9059", 12.0, green, weight=700)
    s.line(sx_l(v30_90), y90, x_ref_l, y90, green, sw=2.1)
    s.ringed_dot(sx_l(v30_90), y90, green, c["green_fill"], r=4.8)
    s.text(lx + lw - 92, y90 + 4, f"{v30_90:.4f}", 11.5, green, weight=700, anchor="end", mono=True)
    s.text(lx + lw - 18, y90 + 4, f"{rd.signed(rd.change(v30_90, t0_rx), 2)}%", 11.5, green, weight=700, anchor="end", mono=True)

    # Bottom calm editorial callout (separated by 1px hairline)
    s.line(lx + 16, ly + 388, lx + lw - 16, ly + 388, c["hair"], sw=1.0)
    s.text(
        lx + 18,
        ly + 412,
        f"2-seed pooled vs v2.7: {rd.signed(rd.V30_DOMAINS['mix'], 5)} BPB (p = 1.000)",
        12.0,
        green,
        weight=600,
    )
    s.text(
        lx + 18,
        ly + 434,
        f"OOD Wiki {rd.signed(rd.V30_DOMAINS['wiki'], 5)} ({w_won}/{w_tot} docs) \u00b7 0 inference cost",
        11.0,
        c["ink2"],
        mono=True,
    )
    s.text(
        lx + 18,
        ly + 455,
        f"{rd.V30_META['active_params'] / 1e6:.2f}M active / {rd.V30_META['stored_params'] / 1e6:.1f}M stored \u00b7 seeds 4829 & 9059",
        11.0,
        c["ink3"],
        tabular=True,
    )

    # ======================================================================
    # Bottom-Right Panel: 131.8M G4 Blackwell Scaling Ladder & Domain Gains
    # ======================================================================
    rx, ry_p, rw, rh = 528, 440, 484, 476
    s.card(rx, ry_p, rw, rh)
    s.card_header(rx, ry_p, rw, "Arena 3 \u00b7 131.8M tok (G4 Blackwell)", "60.31M Active")

    # Upper sub-block: 5-step architecture ladder
    s.text(rx + 18, ry_p + 59, "Milestone", 11.0, c["ink3"], weight=600, mono=True)
    s.text(rx + rw - 92, ry_p + 59, "Mix BPB", 11.0, c["ink3"], weight=600, anchor="end", mono=True)
    s.text(rx + rw - 18, ry_p + 59, "vs Base", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    rg0, rg1 = rx + 190, rx + 334
    sx_r = _lin(0.920, 1.046, rg0, rg1)
    rg_top, rg_bot = ry_p + 68, ry_p + 202
    for gv in (0.93, 0.98, 1.03):
        gx = sx_r(gv)
        s.line(gx, rg_top, gx, rg_bot, c["hair"], sw=1.0)
        s.text(gx, rg_bot + 13, f"{gv:.2f}", 11.0, c["ink3"], anchor="middle", mono=True)
    x_ref_r = sx_r(t0_g4["mix"])
    e1_idx = rd.ORDER.index("E1")
    s.rect(rx + 10, ry_p + 81 + e1_idx * 27 - 12, rw - 20, 24, c["blue_fill"], stroke=blue, sw=1.0, rx=6.0, stroke_opacity=0.45)
    s.line(x_ref_r, rg_top, x_ref_r, rg_bot, c["axis"], sw=1.25)

    g4_labels = {
        k: rd.MILESTONES[k].replace(" v2 ", " v2.0 ").replace(" track", "")
        for k in rd.ORDER
    }
    for i, k in enumerate(rd.ORDER):
        y = ry_p + 81 + i * 27
        v = rd.SUMMARY[k]["mix"]
        col = c["series"][k]
        is_best = k == "E1"
        is_nomtp = k == "E4"
        s.text(
            rx + 18,
            y + 4,
            g4_labels[k],
            11.5,
            blue if is_best else (green if is_nomtp else (c["ink"] if k == "T0" else c["ink2"])),
            weight=600 if is_best or is_nomtp else 400,
        )
        if k != "T0":
            s.line(sx_r(v), y, x_ref_r, y, col, sw=1.8 if is_best else 1.5, dash="4 2.5" if is_nomtp else None)
        s.ringed_dot(sx_r(v), y, col, c["blue_fill"] if is_best else c["panel"], r=4.3 if is_best else 3.9)
        s.text(rx + rw - 92, y + 4, f"{v:.4f}", 11.5, blue if is_best else c["ink2"], weight=600 if is_best else 400, anchor="end", mono=True)
        pct_s = "base" if k == "T0" else f"{rd.signed(rd.change(v, t0_g4['mix']), 2)}%"
        s.text(
            rx + rw - 18,
            y + 4,
            pct_s,
            11.5,
            c["ink3"] if k == "T0" else (blue if is_best else (green if is_nomtp else c["ink2"])),
            weight=600 if is_best or is_nomtp else 400,
            anchor="end",
            mono=True,
        )

    # Hairline separator before lower domain sub-block
    s.line(rx + 16, ry_p + 225, rx + rw - 16, ry_p + 225, c["hair"], sw=1.0)
    s.text(rx + 18, ry_p + 244, "Domain gains vs Transformer", 12.5, c["ink"], weight=600)
    s.text(rx + rw - 18, ry_p + 244, "best BPB \u00b7 \u0394%", 11.0, c["ink3"], anchor="end", mono=True)
    s.legend_strip(rx + 18, ry_p + 261, ((blue, "Joint-MTP best"), (green, "No-MTP best")), gap=16.0)

    dom_specs = (
        ("mix", "Overall Mix"),
        ("code", "Code"),
        ("wiki", "Held-Out Wiki"),
        ("rare", "Repeat-Rare"),
        ("human", "HumanEval"),
        ("mbpp", "MBPP"),
    )
    bx0, bw_max = rx + 132, 198
    for i, (dkey, dlabel) in enumerate(dom_specs):
        y = ry_p + 280 + i * 22.0
        p_e1 = rd.change(e1_g4[dkey], t0_g4[dkey])
        p_e4 = rd.change(e4_g4[dkey], t0_g4[dkey])
        nomtp_wins = p_e4 < p_e1
        best_val = e4_g4[dkey] if nomtp_wins else e1_g4[dkey]
        best_pct = p_e4 if nomtp_wins else p_e1
        bar_col = green if nomtp_wins else blue
        s.text(rx + 18, y + 3.5, dlabel, 11.5, c["ink"], weight=600 if dkey in ("rare", "human", "mix") else 400)
        s.rect(bx0, y - 4, bw_max, 8, c["hair"], rx=4.0)
        s.rect(bx0, y - 4, max(8.0, bw_max * min(1.0, abs(best_pct) / 25.0)), 8, bar_col, rx=4.0)
        s.text(rx + rw - 82, y + 3.5, f"{best_val:.4f}", 11.0, c["ink2"], anchor="end", mono=True)
        s.text(rx + rw - 18, y + 3.5, f"{rd.signed(best_pct, 1)}%", 11.5, bar_col, weight=600, anchor="end", mono=True)

    # Bottom No-MTP / KoraFlash editorial note
    s.line(rx + 16, ry_p + 412, rx + rw - 16, ry_p + 412, c["hair"], sw=1.0)
    s.text(
        rx + 18,
        ry_p + 434,
        f"No-MTP leads Wiki {e4_g4['wiki']:.4f} \u00b7 MBPP {e4_g4['mbpp']:.4f} \u00b7 ARC {e4_g4['arc']:.1%}",
        11.5,
        green,
        weight=600,
    )
    s.text(
        rx + 18,
        ry_p + 455,
        f"{e1_g4['active'] / 1e6:.2f}M active with MTP ({e4_g4['active'] / 1e6:.2f}M without) \u00b7 "
        f"{e1_g4['params'] / 1e6:.1f}M stored MoE",
        11.0,
        c["ink3"],
        tabular=True,
    )

    # Seamless canvas footer
    s.text(
        28,
        H - 18,
        "Three controlled arenas: 19.7M (1 GiB Burn Vulkan), 65.8M (RX 7900 XTX), 131.8M (G4 Blackwell) \u2014 do not compare raw BPB across arenas.",
        11.0,
        c["ink3"],
    )
    return s.render()


# ---------------------------------------------------------------------------
# 2. Kora v3.0 Benchmarks & Two-Seed Breakthrough
# ---------------------------------------------------------------------------


def build_v30_benchmarks(theme: str, rd=None) -> str:
    """Build minimalist monograph Kora v3.0 two-seed replication, synergy, domains & engines figure."""
    rd = _get_rd(rd)
    W, H = 1040, 826
    v30_48, v30_90 = rd.V30_REP["V30E"]
    v27_48, v27_90 = rd.V30_REP["V27"]
    v5_48, v5_90 = rd.V30_REP["V5"]
    sp_v27 = abs(v27_90 - v27_48)
    sp_v5 = abs(v5_90 - v5_48)
    sp_v30 = abs(v30_90 - v30_48)
    tighter = sp_v27 / sp_v30
    base48 = v27_48
    d_e3 = rd.V30_FACTORIAL["E3"] - base48
    d_e5 = rd.V30_FACTORIAL["E5"] - base48
    d_e24 = rd.V30_FACTORIAL["E24"] - base48
    d_add = d_e3 + d_e5 + d_e24
    d_obs = rd.V30_FACTORIAL["V30E"] - base48
    d_syn = d_obs - d_add
    w_won, w_tot = rd.V30_DOMAINS["wiki_wins"]
    lamb_d = rd.V30_LAMBADA["cand_pct"] - rd.V30_LAMBADA["base_pct"]
    pct_t0 = rd.change(v30_90, rd.V30_META["t0_mix"])
    eng = rd.V30_ENGINES
    gain_p2 = rd.change(eng["rocm_p4_turbo"], eng["rocm_p2"])
    uniq_base = sum(rd.V30_CURE["v27_sem_uniq"]) / len(rd.V30_CURE["v27_sem_uniq"])
    uniq_v30 = sum(rd.V30_CURE["v30_sem_uniq_9059"]) / len(rd.V30_CURE["v30_sem_uniq_9059"])
    ero_v30 = 0.5 * (rd.V30_CURE["v30_erosion_4829"] + rd.V30_CURE["v30_erosion_9059"])

    title = "Kora v3.0 Benchmarks & Two-Seed Breakthrough"
    desc = (
        "Minimalist monograph four-panel Kora v3.0 benchmark figure covering two independent 256 MiB training "
        "seeds (4829 and 9059) on the 103.8M stored / 56.6M active architecture. Summarizes the 0.9765 BPB "
        "record (11.75 percent below the matched Transformer, pooled delta -0.00352 BPB), out-of-distribution "
        "Wikipedia gains (-0.00807 BPB, 114 of 124 documents won), pooled LAMBADA exact accuracy lift "
        "(+0.65 percentage points, McNemar p = 0.0093), 2.97x tighter seed spread, super-additive factorial "
        "synergy (-0.00344 BPB) with structural cures, pooled domain deltas, and zero-overhead GPU and native "
        "Rust CPU engines."
    )
    s = _ChartSvg("v30bench", W, H, theme, rd, title, desc)
    c = s.c
    green, blue, amber, red = c["green"], c["blue"], c["amber"], c["red"]

    # Header directly on seamless canvas
    s.text(28, 42, title, 21.5, c["ink"], weight=700)
    s.text(
        28,
        64,
        f"103.8M stored / 56.6M active \u00b7 256 MiB ({rd.V30_META['tokens_total'] / 1e6:.2f}M tokens/seed) "
        f"\u00b7 seeds 4829 & 9059 \u00b7 RX 7900 XTX & CPU Q4_0",
        12.5,
        c["ink2"],
    )
    s.legend_strip(
        28,
        86,
        (
            (c["neutral"], "v2.7 / Pass 2 baseline"),
            (blue, "Intermediate / sub-domain"),
            (green, "Kora v3.0-E winner / key"),
            (amber, "Partial ablation / LAMBADA"),
            (red, "Additive sum (no synergy)"),
        ),
        gap=14.0,
    )

    # Top 4-column unified hairline KPI strip
    kpi_items = [
        {
            "value": f"{v30_90:.4f} BPB",
            "label": "New Best Mix \u00b7 seed 9059",
            "subs": (
                f"{rd.signed(pct_t0, 2)}% vs Transformer",
                f"Pooled {rd.signed(rd.V30_DOMAINS['mix'], 5)} (p = 1.000)",
            ),
            "accent": green,
        },
        {
            "value": f"{rd.signed(rd.V30_DOMAINS['wiki'], 4)} BPB",
            "label": "OOD Wikipedia (2-seed pool)",
            "subs": (
                f"p = 1.000 \u00b7 {w_won}/{w_tot} docs won",
                f"{w_won / w_tot:.1%} win rate across seeds",
            ),
            "accent": green,
        },
        {
            "value": f"{rd.signed(lamb_d, 2)} pp",
            "label": "LAMBADA Exact Accuracy",
            "subs": (
                f"McNemar p = {rd.V30_LAMBADA['p_exact']:.4f}",
                f"2N = {rd.V30_LAMBADA['pooled_n']:,} \u00b7 peak {rd.V30_LAMBADA['peak_4829_pct']:.2f}%",
            ),
            "accent": amber,
        },
        {
            "value": f"0 Cost \u00b7 {eng['rocm_p4_turbo'] / 1000:.1f}K",
            "label": "Zero Inference Overhead",
            "subs": (
                f"{eng['cpu_103m_b1']:,.0f} tok/s CPU Q4_0 (B1)",
                f"ROCm Pass 4 {eng['rocm_p4_turbo'] / 1000:.1f}K tok/s GPU",
            ),
            "accent": blue,
            "val_size": 20.0,
        },
    ]
    s.kpi_strip(28, 102, 984, 98, kpi_items)

    # ======================================================================
    # Panel A (Top-Left): Two-Seed Independent Replication
    # ======================================================================
    pa_x, pa_y, pa_w, pa_h = 28, 216, 484, 286
    s.card(pa_x, pa_y, pa_w, pa_h)
    s.card_header(pa_x, pa_y, pa_w, "Two-Seed Replication (256 MiB)", "103.8M / A56.6M")

    # Legend & column labels
    s.text(pa_x + 18, pa_y + 60, "Model", 11.0, c["ink3"], weight=600, mono=True)
    s.rect(pa_x + 168, pa_y + 52, 13, 7, c["panel"], stroke=c["neutral"], sw=1.2, rx=2.5)
    s.text(pa_x + 187, pa_y + 60, "seed 4829", 11.0, c["ink2"], mono=True)
    s.rect(pa_x + 270, pa_y + 52, 13, 7, c["neutral"], rx=2.5)
    s.text(pa_x + 289, pa_y + 60, "seed 9059", 11.0, c["ink2"], mono=True)
    s.text(pa_x + pa_w - 18, pa_y + 60, "Mix BPB", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    bx0, bx1 = pa_x + 178, pa_x + pa_w - 84
    sx_a = _lin(0.9730, 0.9845, bx0, bx1)
    ga_top, ga_bot = pa_y + 72, pa_y + 219
    for gv in (0.974, 0.977, 0.980, 0.983):
        gx = sx_a(gv)
        s.line(gx, ga_top, gx, ga_bot, c["hair"], sw=1.0)
        s.text(gx, ga_bot + 16, f"{gv:.3f}", 11.0, c["ink3"], anchor="middle", mono=True)
    s.line(bx0, ga_bot, bx1, ga_bot, c["axis"], sw=1.1)

    rep_rows = (
        ("Kora v2.7", f"spread {sp_v27:.4f}", v27_48, v27_90, c["panel"], c["neutral"], c["series"]["T0"], c["ink"], c["ink3"], False),
        ("Bilinear Copy Verify", f"2/2 PROMOTE \u00b7 {sp_v5:.4f}", v5_48, v5_90, c["blue_fill"], blue, blue, c["ink"], blue, False),
        ("Kora v3.0-E", f"{sp_v30:.4f} \u00b7 {tighter:.2f}\u00d7 tighter", v30_48, v30_90, c["panel"], green, green, green, green, True),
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

    # Bottom hairline summary inside Panel A
    s.line(pa_x + 16, pa_y + 244, pa_x + pa_w - 16, pa_y + 244, c["hair"], sw=1.0)
    s.text(
        pa_x + pa_w / 2,
        pa_y + 269,
        f"seed 9059: {rd.signed(v30_90 - v27_90, 5)} (p = 1.000) \u00b7 pooled: {rd.signed(rd.V30_DOMAINS['mix'], 5)} BPB",
        11.5,
        green,
        weight=600,
        anchor="middle",
        mono=True,
    )

    # ======================================================================
    # Panel B (Top-Right): Super-Additive Synergy & Structural Cure
    # ======================================================================
    pb_x, pb_y, pb_w, pb_h = 528, 216, 484, 286
    s.card(pb_x, pb_y, pb_w, pb_h)
    s.card_header(pb_x, pb_y, pb_w, "Super-Additive Synergy & Cure", "seed 4829 factorial")

    s.text(pb_x + 18, pb_y + 59, "Factorial ablation (vs v2.7)", 11.0, c["ink3"], weight=600, mono=True)
    s.text(pb_x + pb_w - 18, pb_y + 59, "\u0394Mix BPB", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    fx0, fx1 = pb_x + 184, pb_x + pb_w - 82
    sx_b = _lin(-0.0009, 0.0031, fx0, fx1)
    x_zero_b = sx_b(0.0)
    gb_top, gb_bot = pb_y + 68, pb_y + 184
    for gv in (0.0, 0.001, 0.002, 0.003):
        gx = sx_b(gv)
        s.line(gx, gb_top, gx, gb_bot, c["axis"] if gv == 0.0 else c["hair"], sw=1.25 if gv == 0.0 else 1.0)
        glab = "0" if gv == 0.0 else rd.signed(gv, 3)
        s.text(gx, gb_bot + 14, glab, 11.0, c["ink2"] if gv == 0.0 else c["ink3"], weight=600 if gv == 0.0 else 400, anchor="middle", mono=True)
    s.line(fx0, gb_bot, fx1, gb_bot, c["axis"], sw=1.0)

    wf_rows = (
        ("Head Muon + Spike ZClip", 0.0, d_e3, d_e3, amber, False),
        ("Split K/V + Stream Balance", d_e3, d_e3 + d_e5, d_e5, amber, False),
        ("SemBank + Engram Guard", d_e3 + d_e5, d_add, d_e24, amber, False),
        ("Additive sum (expected)", 0.0, d_add, d_add, red, False),
        ("Kora v3.0-E (combined)", d_obs, 0.0, d_obs, green, True),
    )
    wf_ys = (pb_y + 79, pb_y + 101, pb_y + 123, pb_y + 145, pb_y + 170)
    for i, ((wlbl, s0, s1, dval, col, is_comb), ymid) in enumerate(zip(wf_rows, wf_ys)):
        if is_comb:
            s.rect(pb_x + 10, ymid - 11, pb_w - 20, 22, c["green_fill"], stroke=green, sw=1.0, rx=6.0, stroke_opacity=0.55)
        s.text(pb_x + 18, ymid + 4, wlbl, 11.5, green if is_comb else c["ink"], weight=700 if is_comb else (600 if i == 3 else 400))
        x_a, x_b = sx_b(s0), sx_b(s1)
        if i in (1, 2):
            s.line(x_a, wf_ys[i - 1] + 5, x_a, ymid - 5, c["axis"], sw=1.0, dash="2.5 2")
        s.rect(min(x_a, x_b), ymid - 4.5, max(5.0, abs(x_b - x_a)), 9, col, rx=4.0)
        if is_comb:
            syn_txt = f"{MINUS}0.00344 synergy" if abs(d_syn + 0.00344) < 5e-5 else f"{rd.signed(d_syn, 5)} synergy"
            s.text(x_zero_b + 8, ymid + 4, syn_txt, 11.0, green, weight=700, mono=True)
        s.text(pb_x + pb_w - 18, ymid + 4, rd.signed(dval, 5), 11.5, col, weight=700 if is_comb or i == 3 else 600, anchor="end", mono=True)

    # Structural cures: clean 3-column hairline-divided footer strip (NO nested boxes!)
    s.line(pb_x + 16, pb_y + 208, pb_x + pb_w - 16, pb_y + 208, c["hair"], sw=1.0)
    cure_cols = (
        ("Late-Tail Erosion", f"+{rd.V30_CURE['v27_erosion']:.4f} \u2192 {abs(ero_v30):.4f}", "zero erosion (2/2)"),
        ("SemBank Active Keys", f"{uniq_base:.1f} \u2192 {uniq_v30:.1f} / 64", "64/64 peak (12/12)"),
        ("L10 Ceiling Sat.", f"{rd.V30_CURE['l10_sat'][0]:.0f}% \u2192 {rd.V30_CURE['l10_sat'][1]:.0f}%", "stream-0 write"),
    )
    cw_c = (pb_w - 24) / 3.0
    for i, (ct, cv, cs) in enumerate(cure_cols):
        cx0 = pb_x + 12 + i * cw_c
        if i > 0:
            s.line(cx0, pb_y + 216, cx0, pb_y + pb_h - 12, c["hair"], sw=1.0)
        mid = cx0 + cw_c / 2
        s.text(mid, pb_y + 228, ct, 11.0, c["ink2"], weight=600, anchor="middle")
        s.text(mid, pb_y + 250, cv, 12.0, green, weight=700, anchor="middle", mono=True)
        s.text(mid, pb_y + 269, cs, 11.0, c["ink3"], anchor="middle")

    # ======================================================================
    # Panel C (Bottom-Left): Pooled Two-Seed Domain Gains
    # ======================================================================
    pc_x, pc_y, pc_w, pc_h = 28, 518, 484, 268
    s.card(pc_x, pc_y, pc_w, pc_h)
    s.card_header(pc_x, pc_y, pc_w, "Pooled Two-Seed Domain Gains", "v3.0-E vs v2.7 \u00b7 p = 1.000", meta_fill=green)
    s.legend_strip(pc_x + 18, pc_y + 57, ((green, "Headline OOD / Rare / Mix"), (blue, "In-domain components")), gap=14.0)

    s.text(pc_x + 18, pc_y + 76, "Domain", 11.0, c["ink3"], weight=600, mono=True)
    s.text(pc_x + pc_w - 18, pc_y + 76, "\u0394BPB (2-seed pool)", 11.0, green, weight=600, anchor="end", mono=True)

    cx0, cx1 = pc_x + 158, pc_x + pc_w - 118
    sx_c = _lin(-0.0088, 0.0, cx0, cx1)
    gc_top, gc_bot = pc_y + 84, pc_y + 224
    for gv in (-0.008, -0.006, -0.004, -0.002, 0.0):
        gx = sx_c(gv)
        s.line(gx, gc_top, gx, gc_bot, c["axis"] if gv == 0.0 else c["hair"], sw=1.25 if gv == 0.0 else 1.0)
        if gv in (-0.008, -0.004, 0.0):
            glab = "0" if gv == 0.0 else rd.signed(gv, 3)
            s.text(gx, gc_bot + 16, glab, 11.0, c["ink2"] if gv == 0.0 else c["ink3"], weight=600 if gv == 0.0 else 400, anchor="middle", mono=True)
    s.line(cx0, gc_bot, cx1, gc_bot, c["axis"], sw=1.0)
    s.text(pc_x + 18, gc_bot + 16, "\u2190 better (lower)", 11.0, green, weight=600, mono=True)

    dom_rows = (
        (f"OOD Wiki ({w_won}/{w_tot})", rd.V30_DOMAINS["wiki"], green, True),
        ("Rare Tokens Mix", rd.V30_DOMAINS["rare"], green, False),
        ("Code", rd.V30_DOMAINS["code"], blue, False),
        ("English", rd.V30_DOMAINS["en"], blue, False),
        ("Mix (45/30/25)", rd.V30_DOMAINS["mix"], green, True),
        ("Cosmopedia", rd.V30_DOMAINS["cosmo"], blue, False),
    )
    for i, (dlbl, dval, col, emph) in enumerate(dom_rows):
        ymid = pc_y + 97 + i * 22.0
        if dlbl.startswith("Mix"):
            s.rect(pc_x + 10, ymid - 10, pc_w - 20, 20, c["green_fill"], stroke=green, sw=1.0, rx=6.0, stroke_opacity=0.5)
        s.text(pc_x + 18, ymid + 4, dlbl, 11.5, green if emph else c["ink"], weight=700 if emph else 500)
        x_end = sx_c(dval)
        s.rect(x_end, ymid - 4.5, max(6.0, cx1 - x_end), 9, col, rx=4.0)
        s.text(pc_x + pc_w - 18, ymid + 4, f"{rd.signed(dval, 5)} BPB", 11.5, col, weight=700 if emph else 600, anchor="end", mono=True)

    # ======================================================================
    # Panel D (Bottom-Right): Local GPU & Native CPU Engines
    # ======================================================================
    pd_x, pd_y, pd_w, pd_h = 528, 518, 484, 268
    s.card(pd_x, pd_y, pd_w, pd_h)
    s.card_header(pd_x, pd_y, pd_w, "Local GPU & Native CPU Engines", "0 Python \u00b7 0 GPU inference")

    # Upper sub-block: RX 7900 XTX Training Ladder (no nested box)
    s.text(pd_x + 18, pd_y + 62, "RX 7900 XTX Training (103.8M / A56.6M)", 12.0, c["ink"], weight=600)
    s.pill(pd_x + pd_w - 16, pd_y + 58, f"+{eng['rocm_p4_gain_p3']:.1f}% vs Pass 3", c["blue_fill"], blue, size=11.0)

    gbx, gbw = pd_x + 162, 134
    gpu_rows = (
        ("ROCm Pass 2", eng["rocm_p2"], f"{eng['rocm_p2'] / 1000:.1f}K tok/s", c["neutral"], False),
        ("ROCm Pass 3", eng["rocm_p3"], f"{eng['rocm_p3'] / 1000:.1f}K tok/s", c["series"]["D4"], False),
        ("Pass 4 Strict", eng["rocm_p4_strict"], f"{eng['rocm_p4_strict'] / 1000:.1f}K tok/s", c["series"]["D4"], False),
        ("Pass 4 Aligned", eng["rocm_p4_aligned"], f"{eng['rocm_p4_aligned'] / 1000:.1f}K tok/s", blue, False),
        ("Pass 4 Turbo graph4", eng["rocm_p4_turbo"], f"{eng['rocm_p4_turbo'] / 1000:.1f}K (+{gain_p2:.0f}% vs Pass 2)", green, True),
    )
    for i, (glbl, gtok, gtxt, col, is_top) in enumerate(gpu_rows):
        ymid = pd_y + 84 + i * 20
        if is_top:
            s.rect(pd_x + 10, ymid - 9.5, pd_w - 20, 19, c["green_fill"], stroke=green, sw=0.9, rx=5.0, stroke_opacity=0.5)
        s.text(pd_x + 18, ymid + 4, glbl, 11.0, green if is_top else c["ink2"], weight=700 if is_top else 400)
        s.rect(gbx, ymid - 4, gbw, 8, c["hair"], rx=4.0)
        s.rect(gbx, ymid - 4, max(6.0, gbw * min(1.0, gtok / 100000.0)), 8, col, rx=4.0)
        s.text(pd_x + pd_w - 18, ymid + 4, gtxt, 11.0, green if is_top else c["ink2"], weight=700 if is_top else 400, anchor="end", mono=True)

    # Hairline divider between GPU and CPU sub-blocks
    s.line(pd_x + 16, pd_y + 184, pd_x + pd_w - 16, pd_y + 184, c["hair"], sw=1.0)

    # Lower sub-block: Native Rust CPU Inference
    s.text(pd_x + 18, pd_y + 206, "Native Rust CPU (AVX-512 \u00b7 Q4_0)", 12.0, c["ink"], weight=600)
    s.pill(pd_x + pd_w - 16, pd_y + 202, "kora-rs-v27", c["green_fill"], green, size=11.0)

    cbx, cbw = pd_x + 132, 116
    # Row 1: 103M Pilot (B1 -> B16)
    yc1 = pd_y + 230
    s.text(pd_x + 18, yc1 + 4, "103M Pilot", 11.5, green, weight=700)
    s.rect(cbx, yc1 - 4.5, cbw, 9, c["hair"], rx=4.0)
    s.rect(cbx, yc1 - 4.5, cbw * (eng["cpu_103m_b16"] / 5800.0), 9, green, rx=4.0)
    w_b1 = cbw * (eng["cpu_103m_b1"] / 5800.0)
    s.rect(cbx, yc1 - 4.5, w_b1, 9, blue, rx=4.0)
    s.line(cbx + w_b1, yc1 - 4.5, cbx + w_b1, yc1 + 4.5, c["panel"], sw=1.6)
    s.text(
        pd_x + pd_w - 18,
        yc1 + 4,
        f"B1 {eng['cpu_103m_b1']:,.0f} \u00b7 B16 {eng['cpu_103m_b16']:,.0f} tok/s",
        11.0,
        green,
        weight=700,
        anchor="end",
        mono=True,
    )

    # Row 2: 510M Synthetic (B1)
    yc2 = pd_y + 253
    s.text(pd_x + 18, yc2 + 4, "510M Synthetic", 11.5, c["ink2"], weight=500)
    s.rect(cbx, yc2 - 4.5, cbw, 9, c["hair"], rx=4.0)
    s.rect(cbx, yc2 - 4.5, cbw * (eng["cpu_510m_b1"] / 5800.0), 9, c["neutral"], rx=4.0)
    s.text(
        pd_x + pd_w - 18,
        yc2 + 4,
        f"B1 {eng['cpu_510m_b1']:,.0f} tok/s \u00b7 zero Python",
        11.0,
        c["ink2"],
        anchor="end",
        mono=True,
    )

    # Seamless canvas footer
    s.text(
        28,
        H - 18,
        f"Pooled 2-seed bootstrap (5,000 draws/seed, 798 paired doc evals) & exact McNemar "
        f"(2N = {rd.V30_LAMBADA['pooled_n']:,}) \u00b7 zero inference overhead",
        11.0,
        c["ink3"],
    )
    return s.render()


# ---------------------------------------------------------------------------
# 3. Kora v2.7 Benchmarks, Learning Curves & GPU Engines
# ---------------------------------------------------------------------------


def build_v27_benchmarks(theme: str, rd=None) -> str:
    """Build minimalist monograph Kora v2.7 ladder, learning curves, lifts & GPU engines figure."""
    rd = _get_rd(rd)
    W, H = 1040, 802
    m25, m27 = rd.V27_METRICS["V25"], rd.V27_METRICS["V27"]
    t0, v2 = rd.V27_LADDER["T0"], rd.V27_LADDER["V2"]
    v25, v26, v27 = rd.V27_LADDER["V25"], rd.V27_LADDER["V26"], rd.V27_LADDER["V27"]
    eng = rd.V27_ENGINES
    bw_x = eng["bw_pass2"] / eng["bw_base"]

    title = "Kora v2.7 Benchmarks & GPU Training Engines"
    desc = (
        "Minimalist monograph four-panel Kora v2.7 benchmark figure on RX 7900 XTX at 65.83M targets: "
        "validation Mix BPB progression from Transformer (1.1066) to Kora v2.7 (0.9786, -11.56 percent), "
        "validation BPB learning curves from step 537 to 5,368 distinguishing raw v2.7 (0.99027) and "
        "Tri-SWA averaged weights (0.99007), relative BPB lifts vs RX v2.5, and Blackwell Pass 2 and "
        "ROCm Pass 3 BF16 training engine benchmarks."
    )
    s = _ChartSvg("v27bench", W, H, theme, rd, title, desc)
    c = s.c
    green, blue, amber = c["green"], c["blue"], c["amber"]

    # Header directly on seamless canvas
    s.text(28, 42, title, 21.5, c["ink"], weight=700)
    s.text(
        28,
        64,
        f"{rd.V27_META['tokens_total'] / 1e6:.2f}M targets \u00b7 56.64M active main parameters \u00b7 "
        f"RX 7900 XTX \u00b7 ROCm Pass 2 & Pass 3 \u00b7 seed {rd.V27_META['seed']}",
        12.5,
        c["ink2"],
    )
    s.legend_strip(
        28,
        86,
        (
            (c["series"]["T0"], "Baseline"),
            (amber, "Kora v2.5"),
            (blue, "Kora v2.6 / G4"),
            (green, "Kora v2.7 champion & top lifts"),
        ),
        gap=18.0,
    )

    # Top 4-column unified hairline KPI strip
    kpi_items = [
        {
            "value": f"{rd.signed(rd.change(v27, t0), 2)}%",
            "label": "vs Standard Transformer",
            "subs": (f"{t0:.4f} \u2192 {v27:.4f} Mix BPB",),
            "accent": green,
        },
        {
            "value": f"{rd.signed(v27 - v25, 4)} BPB",
            "label": "vs RX Kora v2.5",
            "subs": (f"{v25:.4f} \u2192 {v27:.4f} \u00b7 {rd.signed(v27 - v2, 4)} vs v2",),
            "accent": green,
            "val_size": 20.0,
        },
        {
            "value": f"{m27['rare']:.4f} Rare",
            "label": "Repeat-Rare \u00b7 Tri-SWA on",
            "subs": (f"{rd.signed(m27['rare'] - m25['rare'], 4)} vs v2.5 ({rd.signed(rd.change(m27['rare'], m25['rare']), 2)}%)",),
            "accent": amber,
            "val_size": 20.0,
        },
        {
            "value": f"{eng['bw_pass2'] / 1000:.1f}K / {eng['rocm_ch_p3'] / 1000:.1f}K",
            "label": "G4 F0 / RX v2.5 \u00b7 tok/s",
            "subs": (f"{bw_x:.3f}\u00d7 G4 \u00b7 +{eng['rocm_ch_gain']:.1f}% ROCm P3",),
            "accent": blue,
            "val_size": 19.0,
        },
    ]
    s.kpi_strip(28, 102, 984, 86, kpi_items)

    # ======================================================================
    # Panel A (Top-Left): RX Validation Mix BPB Ladder
    # ======================================================================
    tl_x, tl_y, tl_w, tl_h = 28, 204, 484, 286
    s.card(tl_x, tl_y, tl_w, tl_h)
    s.card_header(tl_x, tl_y, tl_w, "RX Validation Mix BPB", "lower is better")

    s.text(tl_x + 18, tl_y + 60, "Model \u00b7 ROCm pass", 11.0, c["ink3"], weight=600, mono=True)
    s.text(tl_x + tl_w - 18, tl_y + 60, "Mix BPB (\u0394 vs Transf.)", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    bx0, bx1 = tl_x + 186, tl_x + tl_w - 144
    sx_b = _lin(0.95, 1.115, bx0, bx1)
    g_top, g_bot = tl_y + 70, tl_y + 248
    for gv in (0.95, 1.00, 1.05, 1.10):
        gx = sx_b(gv)
        s.line(gx, g_top, gx, g_bot, c["hair"], sw=1.0)
        s.text(gx, g_bot + 16, f"{gv:.2f}", 11.0, c["ink3"], anchor="middle", mono=True)
    s.line(bx0, g_top, bx0, g_bot, c["axis"], sw=1.1)

    ladder_rows = (
        ("Transformer \u00b7 P2", t0, "base", c["series"]["T0"], False),
        ("+ Kora optimizer \u00b7 P2", rd.V27_LADDER["T0_Opt"], f"{rd.signed(rd.change(rd.V27_LADDER['T0_Opt'], t0), 2)}%", c["series"]["C5"], False),
        ("Frozen Kora v2 \u00b7 P2", v2, f"{rd.signed(rd.change(v2, t0), 2)}%", c["series"]["D4"], False),
        ("Kora v2.5 \u00b7 P3", v25, f"{rd.signed(rd.change(v25, t0), 2)}%", amber, False),
        ("Kora v2.6 \u00b7 P3", v26, f"{rd.signed(rd.change(v26, t0), 2)}%", blue, False),
        ("Kora v2.7 \u00b7 P3", v27, f"{rd.signed(rd.change(v27, t0), 2)}%", green, True),
    )
    for i, (lbl, val, pct, col, is_champ) in enumerate(ladder_rows):
        ry = tl_y + 83 + i * 28.5
        if is_champ:
            s.rect(tl_x + 10, ry - 12, tl_w - 20, 24, c["green_fill"], stroke=green, sw=1.0, rx=6.0, stroke_opacity=0.55)
        s.text(tl_x + 18, ry + 4, lbl, 11.5, green if is_champ else c["ink"], weight=700 if is_champ else 500)
        bw_px = max(8.0, sx_b(val) - bx0)
        s.rect(bx0, ry - 4.5, bw_px, 9, col, rx=4.0)
        if is_champ:
            s.text(bx0 + bw_px + 8, ry + 4, f"{rd.signed(v27 - v26, 4)} vs v2.6", 11.0, green, weight=700, mono=True)
        s.text(
            tl_x + tl_w - 18,
            ry + 4,
            f"{val:.4f} ({pct})",
            11.0,
            green if is_champ else c["ink2"],
            weight=700 if is_champ else 400,
            anchor="end",
            mono=True,
        )

    # ======================================================================
    # Panel B (Top-Right): Validation BPB Learning Curves
    # ======================================================================
    tr_x, tr_y, tr_w, tr_h = 528, 204, 484, 286
    s.card(tr_x, tr_y, tr_w, tr_h)
    s.card_header(tr_x, tr_y, tr_w, "Validation BPB Learning Curves", "steps 537 \u2192 5,368")

    gx0, gx1, gy0, gy1 = tr_x + 62, tr_x + tr_w - 22, tr_y + 56, tr_y + tr_h - 44
    sx_c = _lin(537.0, 5368.0, gx0, gx1)
    sy_c = _lin(0.97, 1.42, gy1, gy0)

    # Subtle late-tail polish shaded band (85%-100% of steps)
    tail_x0 = sx_c(0.85 * rd.V27_META["steps_total"])
    s.rect(tail_x0, gy0, gx1 - tail_x0, gy1 - gy0, c["green_fill"], rx=3.0)
    s.line(tail_x0, gy0, tail_x0, gy1, green, sw=1.0, dash="4 3", opacity=0.7)

    # Horizontal gridlines & Y ticks
    for yv in (1.00, 1.10, 1.20, 1.30, 1.40):
        yy = sy_c(yv)
        s.line(gx0, yy, gx1, yy, c["hair"], sw=1.0)
        s.text(gx0 - 8, yy + 4, f"{yv:.2f}", 11.0, c["ink3"], anchor="end", mono=True)
    # X axis & ticks
    s.line(gx0, gy1, gx1, gy1, c["axis"], sw=1.1)
    for xv, xlab in ((537, "537"), (2000, "2K"), (3500, "3.5K"), (5368, "5,368")):
        xx = sx_c(xv)
        s.line(xx, gy1, xx, gy1 + 4, c["axis"], sw=1.0)
        s.text(xx, gy1 + 17, xlab, 11.0, c["ink3"], anchor="middle", mono=True)
    s.text((gx0 + gx1) / 2, gy1 + 34, "Training steps (85\u2013100% shaded = late-tail polish)", 11.0, c["ink3"], anchor="middle")

    # Raw probe curves (step 537 onward)
    for key, col, sw_c, dash_c in (
        ("V25", amber, 2.0, None),
        ("V26", blue, 2.0, "5 3"),
        ("V27", green, 2.5, None),
    ):
        pts = [(sx_c(st), sy_c(v)) for st, v in rd.V27_PROBES[key][1:]]
        s.path(pts, col, sw=sw_c, dash=dash_c)
        s.ringed_dot(pts[-1][0], pts[-1][1], col, c["green_fill"], r=3.2)

    # Clean floating hairline legend in open upper-right whitespace
    lg_w, lg_h = 236, 104
    lg_x, lg_y = gx1 - lg_w, gy0 - 4
    s.rect(lg_x, lg_y, lg_w, lg_h, c["canvas"], stroke=s.border, sw=1.0, rx=8.0)
    s.text(lg_x + 12, lg_y + 19, "Final Probe (step 5,368)", 11.5, c["ink"], weight=600)
    legend_rows = (
        ("Kora v2.5", amber, None, f"{rd.V27_PROBES['V25'][-1][1]:.4f}", False),
        ("Kora v2.6", blue, "4 2.5", f"{rd.V27_PROBES['V26'][-1][1]:.4f}", False),
        ("v2.7 raw", green, None, f"{rd.V27_PROBES['V27'][-1][1]:.5f}", True),
    )
    for i, (lname, col, dsh, val_s, bold) in enumerate(legend_rows):
        ly = lg_y + 38 + i * 17.5
        s.line(lg_x + 12, ly - 4, lg_x + 30, ly - 4, col, sw=2.3 if bold else 1.8, dash=dsh)
        s.text(lg_x + 38, ly, lname, 11.5, green if bold else c["ink2"], weight=700 if bold else 400)
        s.text(lg_x + lg_w - 12, ly, val_s, 11.5, green if bold else c["ink"], weight=700 if bold else 400, anchor="end", mono=True)
    s.line(lg_x + 10, lg_y + 81, lg_x + lg_w - 10, lg_y + 81, c["hair"], sw=1.0)
    s.text(
        lg_x + 12,
        lg_y + 96,
        f"After SWA: {m27['swa_bpb']:.5f} ({rd.signed(m27['swa_bpb'] - rd.V27_PROBES['V27'][-1][1], 5)})",
        11.0,
        green,
        weight=600,
        mono=True,
    )

    # ======================================================================
    # Panel C (Bottom-Left): v2.7 vs RX v2.5 Domain Lifts
    # ======================================================================
    bl_x, bl_y, bl_w, bl_h = 28, 506, 484, 256
    s.card(bl_x, bl_y, bl_w, bl_h)
    s.card_header(bl_x, bl_y, bl_w, "v2.7 vs RX v2.5", "bar = relative %, number = \u0394BPB")

    s.text(bl_x + 18, bl_y + 60, "BPB metric", 11.0, c["ink3"], weight=600, mono=True)
    s.text(bl_x + bl_w - 104, bl_y + 60, "v2.7", 11.0, c["ink3"], weight=600, anchor="end", mono=True)
    s.text(bl_x + bl_w - 18, bl_y + 60, "\u0394 vs v2.5", 11.0, c["ink3"], weight=600, anchor="end", mono=True)

    lift_rows = (
        ("MBPP BPB", m27["mbpp"], m27["mbpp"] - m25["mbpp"], abs(rd.change(m27["mbpp"], m25["mbpp"])), green),
        ("Repeat-Rare", m27["rare"], m27["rare"] - m25["rare"], abs(rd.change(m27["rare"], m25["rare"])), green),
        ("HumanEval", m27["human"], m27["human"] - m25["human"], abs(rd.change(m27["human"], m25["human"])), green),
        ("Code BPB", m27["code"], m27["code"] - m25["code"], abs(rd.change(m27["code"], m25["code"])), blue),
        ("Held-Out Wiki", m27["wiki"], m27["wiki"] - m25["wiki"], abs(rd.change(m27["wiki"], m25["wiki"])), blue),
    )
    lx_bar, lw_max = bl_x + 132, 184
    for i, (dname, v_now, d_abs, pct_mag, col) in enumerate(lift_rows):
        ry = bl_y + 84 + i * 26
        s.text(bl_x + 18, ry + 4, dname, 11.5, c["ink"], weight=600)
        s.rect(lx_bar, ry - 4.5, lw_max, 9, c["hair"], rx=4.0)
        s.rect(lx_bar, ry - 4.5, max(8.0, lw_max * min(1.0, pct_mag / 4.6)), 9, col, rx=4.0)
        s.text(bl_x + bl_w - 104, ry + 4, f"{v_now:.4f}", 11.5, c["ink"], weight=600, anchor="end", mono=True)
        s.text(bl_x + bl_w - 18, ry + 4, rd.signed(d_abs, 4), 11.5, col, weight=700, anchor="end", mono=True)

    # Bottom hairline summary strip inside Panel C
    s.line(bl_x + 16, bl_y + 210, bl_x + bl_w - 16, bl_y + 210, c["hair"], sw=1.0)
    s.text(
        bl_x + bl_w / 2,
        bl_y + 236,
        f"ARC raw {m27['arc']:.1%}  \u00b7  LAMBADA {m27['lambada']:.2%}  \u00b7  Tri-SWA accepted",
        11.5,
        green,
        weight=600,
        anchor="middle",
        mono=True,
    )

    # ======================================================================
    # Panel D (Bottom-Right): BF16 Training Tests
    # ======================================================================
    br_x, br_y, br_w, br_h = 528, 506, 484, 256
    s.card(br_x, br_y, br_w, br_h)
    s.card_header(br_x, br_y, br_w, "BF16 Training Tests", "different models & timings")

    # Upper sub-block: Blackwell G4 Pass 2 (no nested box)
    s.text(br_x + 18, br_y + 64, "G4 synthetic F0 \u00b7 tolerance checked", 12.0, c["ink"], weight=600)
    s.pill(br_x + br_w - 16, br_y + 60, f"{bw_x:.3f}\u00d7", c["blue_fill"], blue, size=11.0)

    eb_x, eb_w = br_x + 132, 214
    for i, (lbl, tok, col, bold) in enumerate((
        ("BF16 Baseline", eng["bw_base"], c["neutral"], False),
        ("Pass 2", eng["bw_pass2"], blue, True),
    )):
        ry = br_y + 90 + i * 26
        s.text(br_x + 18, ry + 4, lbl, 11.5, col if bold else c["ink2"], weight=700 if bold else 400)
        s.rect(eb_x, ry - 4.5, eb_w, 9, c["hair"], rx=4.0)
        s.rect(eb_x, ry - 4.5, eb_w * (tok / eng["bw_pass2"]), 9, col, rx=4.0)
        s.text(
            br_x + br_w - 18,
            ry + 4,
            f"{tok / 1000:.1f}K tok/s",
            11.5,
            col if bold else c["ink2"],
            weight=700 if bold else 400,
            anchor="end",
            mono=True,
        )

    # Hairline divider between G4 and RX sub-blocks
    s.line(br_x + 16, br_y + 136, br_x + br_w - 16, br_y + 136, c["hair"], sw=1.0)

    # Lower sub-block: RX 7900 XTX ROCm Pass 3
    s.text(br_x + 18, br_y + 158, "RX 7900 XTX ROCm Pass 3 (fast)", 12.0, c["ink"], weight=600)
    s.pill(
        br_x + br_w - 16,
        br_y + 154,
        f"+{eng['rocm_ch_gain']:.1f}% \u00b7 {eng['rocm_ch_res_gib']:.2f} GiB",
        c["green_fill"],
        green,
        size=11.0,
    )

    rb_x, rb_w = br_x + 106, 152
    for i, (lbl, p2_t, p3_t, gain_pct, col) in enumerate((
        ("Kora v2", eng["rocm_f0_p2"], eng["rocm_f0_p3"], eng["rocm_f0_gain"], blue),
        ("Kora v2.5", eng["rocm_ch_p2"], eng["rocm_ch_p3"], eng["rocm_ch_gain"], green),
    )):
        ry = br_y + 184 + i * 26
        s.text(br_x + 18, ry + 4, lbl, 11.5, col, weight=700)
        s.rect(rb_x, ry - 4.5, rb_w, 9, c["hair"], rx=4.0)
        s.rect(rb_x, ry - 4.5, rb_w * (p3_t / 70000.0), 9, col, rx=4.0)
        p2_w = rb_w * (p2_t / 70000.0)
        s.rect(rb_x, ry - 4.5, p2_w, 9, c["neutral"], rx=4.0)
        s.line(rb_x + p2_w, ry - 4.5, rb_x + p2_w, ry + 4.5, c["panel"], sw=1.6)
        s.text(
            br_x + br_w - 18,
            ry + 4,
            f"{p2_t / 1000:.1f}K \u2192 {p3_t / 1000:.1f}K (+{gain_pct:.1f}%)",
            11.0,
            col,
            weight=700,
            anchor="end",
            mono=True,
        )

    s.text(
        br_x + 18,
        br_y + 238,
        f"Wave 11 v2.7 steady: {m27['tok_s'] / 1000:.1f}K tok/s \u00b7 {m27['peak_res_gib']:.3f} GiB reserved",
        11.0,
        c["ink3"],
        mono=True,
    )

    # Seamless canvas footer
    s.text(
        28,
        H - 18,
        f"Wave 11 minus v2.6 \u00b7 95% document CI {rd.ci_label(rd.WAVE11_CI)} \u00b7 5,000/5,000 Mix wins \u00b7 "
        f"validation overlaps with SWA selection",
        11.0,
        c["ink3"],
    )
    return s.render()
