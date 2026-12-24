#!/usr/bin/env python3
"""Render Kora's README figures as light and GitHub-dark SVG pairs.

Figures written next to this script:

    kora_architecture_{light,dark}.svg     The Kora architecture
    kora_block_anatomy_{light,dark}.svg    One decoder layer: Standard Transformer vs Kora
    kora_vs_transformer_{light,dark}.svg   60.31M-parameter head-to-head at 131.8M tokens
    kora_learning_curves_{light,dark}.svg  Validation BPB vs tokens and vs GPU wall-clock

All four figures share one design system: a cool-gray stage, borderless panels,
white cards with hairline strokes, cobalt blue for computation, emerald for
memory, charcoal for the output endpoint and thin orthogonal connectors.

Every benchmark number comes from benchmarks/kora_v23_512/summary.json and
bootstrap.json (run arena_v9_512_top4, code digest be153540). The values,
including the 21 validation probes per model, are embedded below verbatim, so
the script needs no inputs. `--verify` re-reads those JSON files and checks
that every embedded value still matches exactly.

Usage:
    python render_diagrams.py            write the 8 SVG files
    python render_diagrams.py --verify   check the embedded data, then write
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
BENCH = OUT.parent.parent / "benchmarks" / "kora_v23_512"

# ---------------------------------------------------------------------------
# Data. Exact copies from benchmarks/kora_v23_512/summary.json (weighted_bpb,
# domains.code.bpb, domains.wiki.bpb, rare_bpb, cost.params,
# cost.matrix_plus_conv_token, cost.logical_layers, train.seconds, train.tokens,
# train.validation) and bootstrap.json (comparisons.<model>_minus_T0).
# Never edit by hand; `--verify` proves they still match.
# ---------------------------------------------------------------------------

ORDER = ("T0", "C0", "C4", "C5")
RUNS = {
    "T0": "T0_VanillaTransformer",
    "C0": "C0_FastUltra",
    "C4": "C4_NorMuon",
    "C5": "C5_NorMuon_CWD",
}
NAMES = {
    "T0": "Standard Transformer",
    "C0": "Kora (Fast Backbone)",
    "C4": "Kora + NorMuon",
    "C5": "Kora + NorMuon + CWD",
}

SUMMARY = {
    "T0": {
        "mix": 1.037717385491881,
        "code": 0.7777583625156779,
        "wiki": 1.533090555355234,
        "rare": 0.835023506547433,
        "params": 60310672,
        "flops": 138413056,
        "layers": 12,
        "seconds": 477.5665115039992,
        "tokens": 131761154,
    },
    "C0": {
        "mix": 0.9988215310652757,
        "code": 0.7295377968237919,
        "wiki": 1.4590824779756875,
        "rare": 0.7080448053346371,
        "params": 60310672,
        "flops": 119924866,
        "layers": 12,
        "seconds": 702.5117016029981,
        "tokens": 131761154,
    },
    "C4": {
        "mix": 0.9898808434780093,
        "code": 0.7219504051062885,
        "wiki": 1.451665468856984,
        "rare": 0.7021003500369791,
        "params": 60310672,
        "flops": 119924866,
        "layers": 12,
        "seconds": 707.0852376699986,
        "tokens": 131761154,
    },
    "C5": {
        "mix": 0.9799675193282935,
        "code": 0.7136161933089025,
        "wiki": 1.439878098666697,
        "rare": 0.6926977431570187,
        "params": 60310672,
        "flops": 119924866,
        "layers": 12,
        "seconds": 712.1136451759994,
        "tokens": 131761154,
    },
}

BOOTSTRAP_DRAWS = 5000
BOOTSTRAP = {  # delta vs Standard Transformer: (estimate, ci95_low, ci95_high)
    "C0": {
        "mix": (-0.0388958544266057, -0.04051481641666892, -0.03711260915229802),
        "code": (-0.04822056569188593, -0.05176563921962208, -0.04412454543128565),
        "wiki": (-0.07400807737954662, -0.07841644023771104, -0.06978229927949596),
        "rare": (-0.12697870121279586, -0.13839798718173257, -0.11776443383875736),
    },
    "C4": {
        "mix": (-0.047836542013872, -0.049518302464739185, -0.0460831926122022),
        "code": (-0.055807957409389375, -0.05883379999069449, -0.05244974170019369),
        "wiki": (-0.08142508649824998, -0.08545880893109621, -0.07745905280756975),
        "rare": (-0.13292315651045383, -0.14434707319130594, -0.12354039392670804),
    },
    "C5": {
        "mix": (-0.05774986616358779, -0.059503858256123525, -0.055855511389317936),
        "code": (-0.0641421692067754, -0.0673885331672865, -0.0606686698861866),
        "wiki": (-0.09321245668853706, -0.09764876879508938, -0.08887206102003363),
        "rare": (-0.14232576339041425, -0.15385552080163012, -0.132944607423436),
    },
}

CURVES = {  # train.validation probes: (step, tokens, seconds, mix_bpb)
    "T0": (
        (0, 0, 2.589124129000993, 3.4479547223631792),
        (536, 6586368, 28.551006483998208, 1.8579945229466879),
        (1073, 13185024, 52.19374860899916, 1.5175257012749002),
        (1609, 19771392, 75.79240501399909, 1.3969542316013144),
        (2145, 26357760, 99.40985341499982, 1.336823000750775),
        (2682, 32956416, 123.0813428529982, 1.3140853479122698),
        (3218, 39542784, 146.71267537099993, 1.2845080635056143),
        (3754, 46129152, 170.33435057099996, 1.2527861383280294),
        (4291, 52727808, 193.98800907300028, 1.2435874107083558),
        (4827, 59314176, 217.60367799400046, 1.2140112469533624),
        (5364, 65912832, 241.26809975500146, 1.1974645733016742),
        (5900, 72499200, 264.88582743499865, 1.1872714862841687),
        (6436, 79085568, 288.50957935399856, 1.1631011379645124),
        (6973, 85684224, 312.1705556650013, 1.1414183004799128),
        (7509, 92270592, 335.78471112699845, 1.1309613726035794),
        (8045, 98856960, 359.3920736500004, 1.109691231928677),
        (8582, 105455616, 383.05630286000087, 1.0951052565823556),
        (9118, 112041984, 406.6806304890015, 1.0829247752500004),
        (9654, 118628352, 430.3024060889984, 1.07145627557716),
        (10191, 125227008, 453.9627947100016, 1.0585420592993688),
        (10727, 131761154, 477.5662257440017, 1.0566032187238086),
    ),
    "C0": (
        (0, 0, 0.6800613279992831, 2.7181043983564774),
        (536, 6586368, 40.46716688000015, 1.5150010359770187),
        (1073, 13185024, 75.33634404599798, 1.3477432837337353),
        (1609, 19771392, 110.12882870899921, 1.2762814530714366),
        (2145, 26357760, 144.92980236099902, 1.2379586259789543),
        (2682, 32956416, 179.79880432699792, 1.2162149192831593),
        (3218, 39542784, 214.6231606029978, 1.1975973972594436),
        (3754, 46129152, 249.43384106200028, 1.1722265912164738),
        (4291, 52727808, 284.2975549490002, 1.1622130080879434),
        (4827, 59314176, 319.1075522489991, 1.1423107973328865),
        (5364, 65912832, 353.98036780399707, 1.1251403884525562),
        (5900, 72499200, 388.783962194997, 1.114944057273013),
        (6436, 79085568, 423.5973102629978, 1.0994610631084814),
        (6973, 85684224, 458.5383456829986, 1.0844081418572886),
        (7509, 92270592, 493.46370743700027, 1.0733284570042303),
        (8045, 98856960, 528.3493176419979, 1.0589040741911493),
        (8582, 105455616, 563.2190153789998, 1.0466648874994087),
        (9118, 112041984, 598.0306634730005, 1.0372675068468695),
        (9654, 118628352, 632.844456306997, 1.026495797622814),
        (10191, 125227008, 667.7154733940006, 1.0208484774372513),
        (10727, 131761154, 702.5113743529982, 1.0177263497762141),
    ),
    "C4": (
        (0, 0, 0.5817590899969218, 2.7181043983564774),
        (536, 6586368, 40.71154161099912, 1.504825025646852),
        (1073, 13185024, 75.79427192599906, 1.33816684506901),
        (1609, 19771392, 110.80202104299678, 1.263032028769253),
        (2145, 26357760, 145.8302764509972, 1.2258377477968836),
        (2682, 32956416, 180.91797810599746, 1.2070148407320733),
        (3218, 39542784, 215.9466201039977, 1.1861640119832606),
        (3754, 46129152, 250.96825585299666, 1.164094358078902),
        (4291, 52727808, 286.04497068099954, 1.1550884440039675),
        (4827, 59314176, 321.0622523509992, 1.1327084494912898),
        (5364, 65912832, 356.19565354599763, 1.1195287240403113),
        (5900, 72499200, 391.32371606099696, 1.1074390658502076),
        (6436, 79085568, 426.45511116599664, 1.0929849806279943),
        (6973, 85684224, 461.640649039, 1.075050982277745),
        (7509, 92270592, 496.7529959179992, 1.0646794766826775),
        (8045, 98856960, 531.868914085997, 1.0477056470142498),
        (8582, 105455616, 566.9823573149988, 1.0386584797580938),
        (9118, 112041984, 602.001442034998, 1.028210386441091),
        (9654, 118628352, 637.0147735969986, 1.0150804935875994),
        (10191, 125227008, 672.0850522049986, 1.0094577466485135),
        (10727, 131761154, 707.0849183799983, 1.0065965745666303),
    ),
    "C5": (
        (0, 0, 0.5924998959999357, 2.7181043983564774),
        (536, 6586368, 41.03423583100084, 1.50491266915131),
        (1073, 13185024, 76.39946202400097, 1.3339010784614176),
        (1609, 19771392, 111.68737025500013, 1.2566080883559707),
        (2145, 26357760, 146.98940754200157, 1.2120896842558504),
        (2682, 32956416, 182.362103473999, 1.1909253750486992),
        (3218, 39542784, 217.66937189999953, 1.1683148788851956),
        (3754, 46129152, 252.97235298799933, 1.142329173522714),
        (4291, 52727808, 288.33064816200203, 1.1314079485264212),
        (4827, 59314176, 323.63003154000035, 1.1103640293554309),
        (5364, 65912832, 358.9928738039998, 1.0971368743557903),
        (5900, 72499200, 394.2826870839999, 1.08584861581281),
        (6436, 79085568, 429.58197609299896, 1.0658716637659595),
        (6973, 85684224, 464.93922121799915, 1.0536022350907555),
        (7509, 92270592, 500.2293287579996, 1.0436612365673714),
        (8045, 98856960, 535.5114671699994, 1.0302641097277339),
        (8582, 105455616, 570.8691537750019, 1.0196574654742983),
        (9118, 112041984, 606.1648216440008, 1.0120593085029426),
        (9654, 118628352, 641.4652618520013, 1.0034449173054245),
        (10191, 125227008, 676.8212578070015, 0.9972154999404667),
        (10727, 131761154, 712.1133082870001, 0.9946983586028857),
    ),
}

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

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
        "endpoint": "#212b34",
        "endpoint_stroke": "#212b34",
        "on_endpoint": "#ffffff",
        "on_endpoint2": "#b9c4ce",
        "series": {"T0": "#3e4a57", "C0": "#8bb7e2", "C4": "#5797d6", "C5": "#1d74c6"},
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
        "endpoint": "#29323f",
        "endpoint_stroke": "#3c4757",
        "on_endpoint": "#f0f6fc",
        "on_endpoint2": "#a9b5c1",
        "series": {"T0": "#b1bac4", "C0": "#2f66a0", "C4": "#3e87d6", "C5": "#58a6ff"},
    },
}

FONT_STACK = '-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans",Helvetica,Arial,sans-serif'
MINUS = "\u2212"

# Conservative advance widths per 1000 em: the wider of Segoe UI and Arial
# (bold: the widest of Segoe UI Semibold, Segoe UI Bold and Arial Bold). Used
# only to prove at render time that every label fits inside its box.
_GLYPHS = ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~\u2013\u2014\u2212\xd7\xb7\u2192\u2190\u2191\u2193\u03bb\xb2\xb3\u2295\u2264\u2265\u2016\u2082\u2026\u2019\u0394\u221a\u2211\u2248\xb1'
_W_REG = [278, 284, 392, 591, 556, 889, 800, 230, 333, 333, 417, 684, 278, 400, 278, 390, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 684, 684, 684, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 898, 748, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 302, 379, 302, 684, 556, 333, 556, 588, 500, 589, 556, 313, 589, 566, 242, 242, 500, 242, 861, 566, 586, 588, 589, 348, 500, 339, 566, 500, 723, 500, 500, 500, 334, 260, 334, 684, 556, 1000, 684, 684, 333, 1000, 1000, 500, 500, 500, 366, 366, 750, 685, 685, 459, 750, 1000, 229, 668, 650, 713, 685, 684]
_W_BOLD = [278, 333, 493, 592, 575, 889, 850, 293, 369, 369, 455, 707, 278, 404, 278, 443, 575, 575, 575, 575, 576, 575, 575, 575, 575, 575, 333, 333, 707, 707, 707, 611, 975, 722, 722, 722, 737, 667, 611, 778, 766, 317, 556, 722, 611, 957, 790, 778, 667, 778, 722, 667, 611, 723, 667, 1005, 667, 667, 611, 369, 436, 369, 707, 556, 333, 556, 620, 556, 619, 556, 383, 619, 611, 284, 284, 559, 284, 916, 611, 611, 620, 619, 398, 556, 389, 611, 556, 797, 556, 556, 500, 389, 326, 389, 707, 556, 1000, 707, 707, 333, 1000, 1000, 500, 500, 556, 404, 404, 750, 708, 708, 596, 750, 1000, 290, 719, 650, 713, 708, 707]
_REG = dict(zip(_GLYPHS, _W_REG))
_BOLD = dict(zip(_GLYPHS, _W_BOLD))
_SAFETY = 1.04  # headroom for wider system fonts such as SF Pro
_RICH = re.compile(r"([_^])\{([^}]*)\}")


class LayoutError(RuntimeError):
    """A label would not fit where the layout puts it."""


def parse_rich(s: str) -> list[tuple[str, str]]:
    """Split 'P_{LM} + x^{2}' into (text, kind) runs; kind is '', 'sub' or 'sup'."""
    runs, pos = [], 0
    for m in _RICH.finditer(s):
        if m.start() > pos:
            runs.append((s[pos:m.start()], ""))
        runs.append((m.group(2), "sub" if m.group(1) == "_" else "sup"))
        pos = m.end()
    if pos < len(s):
        runs.append((s[pos:], ""))
    return runs


def text_width(s: str, size: float, weight: int = 400) -> float:
    table = _BOLD if weight >= 600 else _REG
    total = 0.0
    for chunk, kind in parse_rich(s):
        scale = 0.72 if kind else 1.0
        total += sum(table.get(ch, 640) for ch in chunk) * size * scale / 1000
    return total * _SAFETY


def num(v: float) -> str:
    """Compact SVG number."""
    out = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if out in ("-0", "") else out


def signed(v: float, digits: int) -> str:
    out = f"{v:.{digits}f}"
    return out.replace("-", MINUS)


# ---------------------------------------------------------------------------
# SVG writer
# ---------------------------------------------------------------------------


class Svg:
    def __init__(self, key: str, width: int, height: int, theme: str, title: str, desc: str):
        self.key, self.w, self.h = key, width, height
        self.c = THEMES[theme]
        self.title, self.desc = title, desc
        self.items: list[str] = []
        self.markers: dict[tuple[str, float], str] = {}
        self.clips: list[str] = []

    # -- defs ---------------------------------------------------------------
    def marker(self, color: str, size: float) -> str:
        key = (color, size)
        if key not in self.markers:
            self.markers[key] = f"{self.key}-a{len(self.markers)}"
        return self.markers[key]

    def clip(self, x: float, y: float, w: float, h: float) -> str:
        cid = f"{self.key}-c{len(self.clips)}"
        self.clips.append(
            f'<clipPath id="{cid}"><rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}"/></clipPath>'
        )
        return cid

    # -- primitives ---------------------------------------------------------
    def rect(self, x, y, w, h, fill, stroke=None, sw=1.0, rx=0.0, dash=None):
        a = f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}"'
        if rx:
            a += f' rx="{num(rx)}"'
        a += f' fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{num(sw)}"'
            if dash:
                a += f' stroke-dasharray="{dash}"'
        self.items.append(a + "/>")

    def circle(self, cx, cy, r, fill, stroke=None, sw=1.0):
        a = f'<circle cx="{num(cx)}" cy="{num(cy)}" r="{num(r)}" fill="{fill}"'
        if stroke:
            a += f' stroke="{stroke}" stroke-width="{num(sw)}"'
        self.items.append(a + "/>")

    def path(self, pts, color, sw=1.4, arrow=None, dash=None, join="miter", cap="butt", clip=None, opacity=None):
        d = "M" + " L".join(f"{num(x)},{num(y)}" for x, y in pts)
        a = f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{num(sw)}"'
        if join != "miter":
            a += f' stroke-linejoin="{join}"'
        if cap != "butt":
            a += f' stroke-linecap="{cap}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if opacity is not None:
            a += f' stroke-opacity="{num(opacity)}"'
        if arrow:
            a += f' marker-end="url(#{self.marker(color, arrow)})"'
        if clip:
            a += f' clip-path="url(#{clip})"'
        self.items.append(a + "/>")

    def text(self, x, y, s, size, fill, weight=400, anchor="start", max_w=None, tabular=False, halo=None):
        """Draw a label; `halo` paints a surface-colored outline so gridlines stop short of the glyphs."""
        width = text_width(s, size, weight)
        if max_w is not None and width > max_w + 0.01:
            raise LayoutError(f"{self.key}: {s!r} needs {width:.1f}px, has {max_w:.1f}px")
        a = f'<text x="{num(x)}" y="{num(y)}" font-size="{num(size)}" fill="{fill}"'
        if weight != 400:
            a += f' font-weight="{weight}"'
        if anchor != "start":
            a += f' text-anchor="{anchor}"'
        if tabular:
            a += ' class="n"'
        if halo:
            a += f' stroke="{halo}" stroke-width="4" stroke-linejoin="round" paint-order="stroke"'
        body, offset = [], 0.0
        for chunk, kind in parse_rich(s):
            target = {"": 0.0, "sub": 0.3 * size, "sup": -0.38 * size}[kind]
            attrs = ""
            if target != offset:
                attrs += f' dy="{num(target - offset)}"'
                offset = target
            if kind:
                attrs += f' font-size="{num(size * 0.72)}"'
            body.append(f"<tspan{attrs}>{escape(chunk)}</tspan>" if attrs else escape(chunk))
        self.items.append(a + ">" + "".join(body) + "</text>")
        return width

    def open_group(self, clip=None):
        self.items.append(f'<g clip-path="url(#{clip})">' if clip else "<g>")

    def close_group(self):
        self.items.append("</g>")

    def render(self) -> str:
        c = self.c
        head = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="{self.key}-t {self.key}-d">',
            f'<title id="{self.key}-t">{escape(self.title)}</title>',
            f'<desc id="{self.key}-d">{escape(self.desc)}</desc>',
            "<defs>",
            f"<style>text{{font-family:{FONT_STACK}}}.n{{font-variant-numeric:tabular-nums}}</style>",
        ]
        for (color, size), mid in self.markers.items():
            head.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="{num(size)}" '
                f'markerHeight="{num(size)}" markerUnits="userSpaceOnUse" orient="auto">'
                f'<path d="M0,1 L10,5 L0,9 Z" fill="{color}"/></marker>'
            )
        head += self.clips
        head.append("</defs>")
        head.append(f'<rect width="{self.w}" height="{self.h}" fill="{c["canvas"]}"/>')
        return "\n".join(head + self.items + ["</svg>"]) + "\n"


# ---------------------------------------------------------------------------
# Shared components
# ---------------------------------------------------------------------------

CARD_KINDS = {
    # fill, stroke, title ink, sub ink
    "compute": ("card", "blue", "blue", "ink3"),
    "memory": ("green_fill", "green", "green", "ink3"),
    "neutral": ("card", "neutral", "ink", "ink3"),
    "state": ("card", "line", "ink", "ink3"),
    "endpoint": ("endpoint", "endpoint_stroke", "on_endpoint", "on_endpoint2"),
    "band": ("band", None, "ink", "ink3"),
}


def header(s: Svg, title: str, subtitle: str) -> None:
    s.text(32, 45, title, 22, s.c["ink"], 700, max_w=s.w - 64)
    s.text(32, 68, subtitle, 13, s.c["ink2"], max_w=s.w - 64)


def footer(s: Svg, note: str) -> None:
    s.text(32, s.h - 17, note, 10.5, s.c["ink3"], max_w=s.w - 64)


def stage(s: Svg, x, y, w, h) -> None:
    s.rect(x, y, w, h, s.c["stage"], rx=8)


def panel(s: Svg, x, y, w, h, title=None, meta=None) -> None:
    s.rect(x, y, w, h, s.c["panel"], rx=5)
    meta_w = 0.0
    if meta:
        meta_w = s.text(x + w - 16, y + 24, meta, 11.5, s.c["ink3"], 500, anchor="end", tabular=True)
    if title:
        s.text(x + 16, y + 24, title, 14, s.c["ink"], 600, max_w=w - 48 - meta_w)


def card(s: Svg, x, y, w, h, title, *subs, kind="compute", size=13.0, sub_size=11.0, pad=10, weight=600, rx=3.0):
    """A labeled box. Each sub is a string or (string, ink_key)."""
    fill, stroke, tcol, scol = (s.c[k] if k else None for k in CARD_KINDS[kind])
    s.rect(x, y, w, h, fill, stroke, sw=1.4, rx=rx)
    lines = [(title, size, weight, tcol)]
    for sub in subs:
        text, ink = (sub, None) if isinstance(sub, str) else sub
        lines.append((text, sub_size, 400, s.c[ink] if ink else scol))
    gaps = [ln[1] + 4.5 for ln in lines[1:]]
    block = 0.72 * size + sum(gaps)
    base = y + h / 2 - block / 2 + 0.72 * size
    for i, (text, fs, fw, ink) in enumerate(lines):
        if i:
            base += gaps[i - 1]
        s.text(x + w / 2, base, text, fs, ink, fw, anchor="middle", max_w=w - 2 * pad)


def bracket(s: Svg, x, y0, y1, color, tick=6.0, side="left", sw=1.3) -> None:
    dx = tick if side == "left" else -tick
    s.path([(x + dx, y0), (x, y0), (x, y1), (x + dx, y1)], color, sw=sw)


def arrow(s: Svg, pts, color=None, size=7.0, sw=1.4) -> None:
    s.path(pts, color or s.c["line"], sw=sw, arrow=size)


def dot(s: Svg, x, y, color, r=2.6) -> None:
    s.circle(x, y, r, color)


def lin(d0: float, d1: float, r0: float, r1: float):
    k = (r1 - r0) / (d1 - d0)
    return lambda v: r0 + (v - d0) * k


def interp(curve, xi: int, x: float, yi: int = 3) -> float:
    """Linear interpolation of probe field yi at position x of field xi."""
    for a, b in zip(curve, curve[1:]):
        if a[xi] <= x <= b[xi]:
            t = (x - a[xi]) / (b[xi] - a[xi])
            return a[yi] + t * (b[yi] - a[yi])
    raise ValueError(f"{x} outside the probed range")


def enter_from_top(points, y_max):
    """Drop the leading probes above y_max and start the line where it crosses y_max."""
    for i, (x, v) in enumerate(points):
        if v <= y_max:
            break
    else:
        raise ValueError("curve never enters the plot")
    if i == 0:
        return points
    (xa, va), (xb, vb) = points[i - 1], points[i]
    t = (y_max - va) / (vb - va)
    return [(xa + t * (xb - xa), y_max)] + points[i:]


def legend_row(s: Svg, x, y, keys, kind="line") -> float:
    """One row of series keys; returns the right edge."""
    for k in keys:
        col = s.c["series"][k]
        if kind == "line":
            s.path([(x, y - 4), (x + 22, y - 4)], col, sw=2.5 if k == "C5" else 2.0, cap="round")
            x += 30
        else:
            s.circle(x + 5, y - 4, 4.5, col)
            x += 16
        w = s.text(x, y, NAMES[k], 12, s.c["ink2"])
        x += w + 26
    return x - 26


def source_note(*files: str) -> str:
    """Footer naming exactly the benchmark files a figure reads."""
    return (f"Data: benchmarks/kora_v23_512 ({', '.join(files)})  \u00b7  "
            "run arena_v9_512_top4  \u00b7  code digest be153540")


# ---------------------------------------------------------------------------
# Figure 1: the Kora architecture
# ---------------------------------------------------------------------------


def build_architecture(theme: str) -> str:
    W, H = 1000, 666
    s = Svg("arch", W, H, theme, "The Kora Architecture",
            "Input embedding, a 16-layer multi-stream decoder fed by the Static Engram tables and "
            "the Shared Semantic Bank, DepthRoute and final RMSNorm, a calibrated LM head and "
            "CopyDoc output, and speculative multi-token prediction.")
    c = s.c
    header(s, "The Kora Architecture",
           "Sixteen decoder layers around a tri-memory stack. Blue marks computation, "
           "green marks memory, charcoal is the output.")
    stage(s, 24, 84, W - 48, H - 108)

    # Lane geometry.
    ax0, ax1 = 42, 330            # trunk panels
    cx0, cx1 = 118, 314           # trunk cards
    tx = (cx0 + cx1) / 2          # trunk line
    lab_x, br_x = 98, 106         # left labels, repeat brackets
    gut_x = 345                   # memory gutter
    bx0, bx1 = 360, 552           # memory lane
    ch_x = 568                    # routing channel
    px0, px1 = 584, 958           # output lane panels
    ix0, ix1 = 598, 944           # output lane cards
    route_y = 100
    ch = 34                       # trunk card height
    blue, green, line = c["blue"], c["green"], c["line"]

    def left_label(y_mid, big=None, small=None):
        if big:
            s.text(lab_x, y_mid + 1, big, 13, blue, 700, anchor="end")
            s.text(lab_x, y_mid + 16, small, 11, c["ink3"], anchor="end")
        else:
            s.text(lab_x, y_mid + 4, small, 11, c["ink3"], anchor="end")

    # ---- Lane A: trunk ----------------------------------------------------
    panel(s, ax0, 116, ax1 - ax0, 270, "Core Stack", "13 layers")
    unit = [154, 198, 242, 286]   # three plain blocks, then the memory-read block
    l3_y = 336
    panel(s, ax0, 412, ax1 - ax0, 138, "Early Stack", "3 layers")
    l2_y, l01_y = 450, 500
    s.rect(cx0, 576, cx1 - cx0, 46, c["band"], rx=4)
    s.text(tx, 596, "Input Embedding", 14, c["ink"], 600, anchor="middle", max_w=cx1 - cx0 - 20)
    s.text(tx, 612, "32,768-token byte-level BPE", 11, c["ink3"], anchor="middle", max_w=cx1 - cx0 - 20)

    # Trunk connectors (drawn before cards so cards sit on top).
    arrow(s, [(tx, 576), (tx, l01_y + ch)])
    arrow(s, [(tx, l01_y), (tx, l2_y + ch)], size=6)
    arrow(s, [(tx, l2_y), (tx, l3_y + ch)])
    arrow(s, [(tx, l3_y), (tx, unit[3] + ch)], size=6)
    for upper, lower in zip(unit, unit[1:]):
        arrow(s, [(tx, lower), (tx, upper + ch)], size=5.5)

    for y in unit[:3]:
        card(s, cx0, y, cx1 - cx0, ch, "Kora Block")
    card(s, cx0, unit[3], cx1 - cx0, ch, "Kora Block", ("+ memory read \u00b7 L4, L8, L12", "green"),
         size=12.5, sub_size=10.5)
    card(s, cx0, l3_y, cx1 - cx0, ch, "Kora Block")
    card(s, cx0, l2_y, cx1 - cx0, ch, "Kora Block", ("+ Static Engram inject", "green"), size=12.5, sub_size=10.5)
    card(s, cx0, l01_y, cx1 - cx0, ch, "Kora Block")

    bracket(s, br_x, unit[0], unit[3] + ch, blue)
    left_label((unit[0] + unit[3] + ch) / 2, "\u00d7 3", "L4\u2013L15")
    left_label(l3_y + ch / 2, small="L3")
    left_label(l2_y + ch / 2, small="L2")
    bracket(s, br_x, l01_y, l01_y + ch, blue)
    left_label(l01_y + ch / 2 - 1, "\u00d7 2", "L0\u2013L1")

    # ---- Lane B: memory ---------------------------------------------------
    read_mid = unit[3] + ch / 2
    sem_y, eng_y = read_mid - 39, l2_y + ch / 2 - 39
    card(s, bx0, sem_y, bx1 - bx0, 78, "Shared Semantic Bank",
         "Latin-Square XOR \u00b7 4\u00d7128\u00d7128", "0% dead slots", kind="memory", size=12.5)
    card(s, bx0, eng_y, bx1 - bx0, 78, "Static Engram Tables",
         "262K\u00d764 \u00b7 131K\u00d764", "injected at L2 \u00b7 L12", kind="memory", size=12.5)
    arrow(s, [(bx0, read_mid - 6), (cx1, read_mid - 6)], green, size=6)
    arrow(s, [(bx0, eng_y + 12), (gut_x, eng_y + 12), (gut_x, read_mid + 6), (cx1, read_mid + 6)], green, size=6)
    arrow(s, [(bx0, l2_y + ch / 2), (cx1, l2_y + ch / 2)], green, size=6)

    # ---- Lane C: output head and speculative decoding --------------------
    s.rect(px0, 116, px1 - px0, 42, c["endpoint"], c["endpoint_stroke"], sw=1.0, rx=3)
    s.text((px0 + px1) / 2, 142, "Calibrated Output", 14.5, c["on_endpoint"], 700, anchor="middle")

    panel(s, px0, 182, px1 - px0, 230, "Output Head", "calibrated copy")
    mix = (ix0, 222, 180, 42)
    guard = (808, 222, ix1 - 808, 42)
    lm = (ix0, 290, 100, 38)
    copy = (714, 290, 186, 38)
    route = (ix0, 354, ix1 - ix0, 40)
    route_mid = route[1] + route[3] / 2

    panel(s, px0, 436, px1 - px0, 186, "Speculative MTP", "k = 1 or 2")
    draft = (ix0, 476, ix1 - ix0, 44)
    verify = (ix0, 548, ix1 - ix0, 44)

    # Connectors first.
    arrow(s, [(tx, unit[0]), (tx, route_y), (ch_x, route_y), (ch_x, route_mid), (route[0], route_mid)])
    arrow(s, [(648, route[1]), (648, lm[1] + lm[3])])
    arrow(s, [(807, route[1]), (807, copy[1] + copy[3])])
    arrow(s, [(648, lm[1]), (648, mix[1] + mix[3])])
    arrow(s, [(746, copy[1]), (746, mix[1] + mix[3])], green)
    arrow(s, [(860, copy[1]), (860, guard[1] + guard[3])], green)
    arrow(s, [(guard[0], mix[1] + 21), (mix[0] + mix[2], mix[1] + 21)], green, size=6)
    s.text((guard[0] + mix[0] + mix[2]) / 2, mix[1] + 15, "\u03bb", 12, green, 700, anchor="middle")
    s.text(654, lm[1] - 9, "P_{LM}", 10.5, c["ink3"])
    s.text(752, copy[1] - 9, "P_{copy}", 10.5, c["ink3"])
    arrow(s, [(720, mix[1]), (720, 158)])
    arrow(s, [(770, route[1] + route[3]), (770, draft[1])])
    arrow(s, [(770, draft[1] + draft[3]), (770, verify[1])])

    card(s, *mix, "Calibrated Mix", "(1 \u2212 \u03bb)\u00b7P_{LM} + \u03bb\u00b7P_{copy}", size=12.5)
    card(s, *guard, "ConfidenceGuard", "confidence gate", kind="memory", size=12.5)
    card(s, *lm, "LM Head", size=12.5)
    card(s, *copy, "CopyDoc Pointer", "copies from the document", kind="memory", size=12.5)
    card(s, *route, "DepthRoute + Final RMSNorm", "each layer reads earlier depth checkpoints", size=12.5)
    card(s, *draft, "MTP Draft Head", "proposes t+2 (k = 1) or t+2, t+3 (k = 2)", size=12.5)
    card(s, *verify, "Bit-Exact Verifier", "accepts drafts or rolls back the caches", size=12.5)
    return s.render()


# ---------------------------------------------------------------------------
# Figure 2: one decoder layer, Standard Transformer vs Kora
# ---------------------------------------------------------------------------


def build_block_anatomy(theme: str) -> str:
    W, H = 1000, 702
    s = Svg("block", W, H, theme, "Inside One Decoder Layer: Standard Transformer vs Kora",
            "Side by side: a pre-norm Transformer layer with one residual stream, and a Kora layer "
            "with doubly-stochastic mHC streams, BOS-causal CanonConv, partial RoPE and a wider "
            "ReLU-squared FFN.")
    c = s.c
    t0, kora = SUMMARY["T0"], SUMMARY["C5"]
    saving = (kora["flops"] - t0["flops"]) / t0["flops"] * 100
    header(s, "Inside One Decoder Layer: Standard Transformer vs Kora",
           f"Same {t0['params'] / 1e6:.2f}M-parameter budget. Neutral parts are shared, blue marks "
           "what Kora changes, green is memory.")
    stage(s, 24, 84, W - 48, H - 130)
    footer(s, source_note("summary.json") + "  \u00b7  FLOPs = matrix + conv per token")

    rows = {7: 176, 6: 236, 5: 296, 4: 356, 3: 416, 2: 476, 1: 536, 0: 596}
    ch = 40
    line, blue, green = c["line"], c["blue"], c["green"]
    rep_y0, rep_y1 = rows[6] - ch / 2, rows[1] + ch / 2   # one layer, repeated

    def repeat(x, color, layers):
        mid = (rep_y0 + rep_y1) / 2
        bracket(s, x, rep_y0, rep_y1, color)
        s.text(x - 8, mid + 1, f"\u00d7 {layers}", 13, color, 700, anchor="end")
        s.text(x - 8, mid + 16, "layers", 11, c["ink3"], anchor="end")

    # ---- Standard Transformer -------------------------------------------
    lx0, lx1 = 42, 422
    panel(s, lx0, 104, lx1 - lx0, 532, "Standard Transformer", f"{t0['flops'] / 1e6:.1f}M FLOPs / token")
    rx = 132                      # residual stream
    c0, c1 = 176, 406             # sublayer cards
    norm_w = 100
    repeat(92, c["ink2"], t0["layers"])
    s.path([(rx, rows[0] - 18), (rx, rows[7] + 18)], line, sw=1.6)
    for r_in, r_op, r_add in ((1, 2, 3), (4, 5, 6)):
        y_in, y_op, y_add = rows[r_in], rows[r_op], rows[r_add]
        dot(s, rx, y_in, line)
        arrow(s, [(rx, y_in), (c0, y_in)], size=6)
        arrow(s, [(c0 + norm_w / 2, y_in - ch / 2), (c0 + norm_w / 2, y_op + ch / 2)], size=6)
        arrow(s, [((c0 + c1) / 2, y_op - ch / 2), ((c0 + c1) / 2, y_add), (rx + 11, y_add)], size=6)
        s.circle(rx, y_add, 10, c["card"], line, sw=1.4)
        s.path([(rx - 5, y_add), (rx + 5, y_add)], line, sw=1.4)
        s.path([(rx, y_add - 5), (rx, y_add + 5)], line, sw=1.4)
        card(s, c0, y_in - ch / 2, norm_w, ch, "RMSNorm", kind="neutral", size=12.5)
    card(s, c0, rows[2] - ch / 2, c1 - c0, ch, "GQA \u00b7 QK-Norm", "Full RoPE", kind="neutral", size=12.5)
    card(s, c0, rows[5] - ch / 2, c1 - c0, ch, "SwiGLU FFN", "3 weight matrices", kind="neutral", size=12.5)
    card(s, rx - 40, rows[0] - 18, 80, 36, "x_{l}", kind="state", size=13.5)
    card(s, rx - 40, rows[7] - 18, 80, 36, "x_{l+1}", kind="state", size=13.5)
    s.text(c0 + 12, rows[0] + 4, "1 residual stream", 11, c["ink3"])

    # ---- Kora -------------------------------------------------------------
    kx0, kx1 = 442, 958
    panel(s, kx0, 104, kx1 - kx0, 532, "Kora Multi-Stream Block",
          f"{kora['flops'] / 1e6:.1f}M FLOPs / token  \u00b7  {signed(saving, 1)}%")
    r1x, r2x = 624, 640           # mHC streams
    k0, k1 = 684, 944             # sublayer cards
    norm_w, canon_x = 90, 798
    canon_mid = (canon_x + k1) / 2
    repeat(592, blue, kora["layers"])
    s.path([(r1x, rows[0] - 18), (r1x, rows[7] + 18)], blue, sw=1.6)
    s.path([(r2x, rows[0] - 18), (r2x, rows[7] + 18)], blue, sw=1.6)
    mem_y = rows[0] - 30
    s.path([(576, mem_y), (r2x, mem_y)], green, sw=1.4)
    dot(s, r1x, mem_y, green)
    dot(s, r2x, mem_y, green)
    card(s, 458, mem_y - 29, 118, 58, "Memory tap", "Static Engram", "Semantic Bank",
         kind="memory", size=12.5, sub_size=10.5, pad=8)
    for r_in, r_op, r_mix, op_title, op_sub, op_kind in (
        (1, 2, 3, "GQA \u00b7 QK-Norm", ("50% Partial RoPE", "blue"), "neutral"),
        (4, 5, 6, "ReLU\u00b2 FFN", "1.5\u00d7 wider \u00b7 2 weight matrices", "compute"),
    ):
        y_in, y_op, y_mix = rows[r_in], rows[r_op], rows[r_mix]
        s.path([(r1x, y_in), (r2x, y_in)], line, sw=1.4)
        dot(s, r1x, y_in, line)
        dot(s, r2x, y_in, line)
        arrow(s, [(r2x, y_in), (k0, y_in)], size=6)
        s.text((r2x + k0) / 2, y_in - 6, "read", 10, c["ink3"], anchor="middle")
        arrow(s, [(k0 + norm_w, y_in), (canon_x, y_in)], size=6)
        arrow(s, [(canon_mid, y_in - ch / 2), (canon_mid, y_op + ch / 2)], size=6)
        arrow(s, [(canon_mid, y_op - ch / 2), (canon_mid, y_mix + ch / 2)], size=6)
        card(s, k0, y_in - ch / 2, norm_w, ch, "RMSNorm", kind="neutral", size=12.5)
        card(s, canon_x, y_in - ch / 2, k1 - canon_x, ch, "CanonConv", "k = 4 \u00b7 BOS-causal", size=12.5)
        card(s, k0, y_op - ch / 2, k1 - k0, ch, op_title, op_sub, kind=op_kind, size=12.5)
        card(s, 604, y_mix - ch / 2, k1 - 604, ch, "mHC Mix & Write", "doubly-stochastic stream mixing", size=12.5)
    card(s, 588, rows[0] - 18, 88, 36, "H_{l}", kind="state", size=13.5)
    card(s, 588, rows[7] - 18, 88, 36, "H_{l+1}", kind="state", size=13.5)
    s.text(k0 + 8, rows[0] + 4, "2 or 4 mHC streams", 11, c["ink3"])
    return s.render()


# ---------------------------------------------------------------------------
# Figure 3: Kora vs Standard Transformer at 131.8M tokens
# ---------------------------------------------------------------------------

METRICS = (
    ("mix", "Overall Mix"),
    ("code", "Code"),
    ("wiki", "Held-Out Wiki"),
    ("rare", "Repeat-Rare"),
)


def build_vs_transformer(theme: str) -> str:
    W, H = 1000, 560
    t0, best = SUMMARY["T0"], SUMMARY["C5"]
    tokens = t0["tokens"] / 1e6
    params = t0["params"] / 1e6
    title = f"Kora vs Standard Transformer ({params:.2f}M Params, {tokens:.1f}M Tokens)"
    s = Svg("vs", W, H, theme, title,
            "Change in bits per byte for three Kora variants relative to a matched Standard "
            "Transformer, with 95% paired bootstrap intervals, plus headline deltas for the best variant.")
    c = s.c
    header(s, title,
           "Equal parameters, data, tokenizer, schedule and GPU. Lower bits per byte (BPB) is better.")
    stage(s, 24, 84, W - 48, H - 130)
    footer(s, source_note("summary.json", "bootstrap.json")
           + "  \u00b7  Overall Mix intervals are narrower than the dots")

    # ---- Left: change in BPB with bootstrap intervals --------------------
    lx0, lx1, py0, py1 = 42, 620, 104, 494
    panel(s, lx0, py0, lx1 - lx0, py1 - py0, "Change in BPB vs Standard Transformer",
          f"95% paired bootstrap CI, {BOOTSTRAP_DRAWS:,} draws")
    legend_row(s, lx0 + 16, 151, ("C0", "C4", "C5"), kind="dot")
    card_x0, card_x1, card_y0, card_y1 = lx0 + 14, lx1 - 14, 166, 480
    s.rect(card_x0, card_y0, card_x1 - card_x0, card_y1 - card_y0, c["card"], rx=4)
    x0, x1 = 252, 584
    sx = lin(-0.16, 0.0, x0, x1)
    top, row_h = 200, 58
    s.text(card_x0 + 16, card_y0 + 22, "BPB: Transformer \u2192 best Kora", 10.5, c["ink3"])
    s.text(x1, card_y0 + 22, "Standard Transformer = 0", 10.5, c["ink3"], anchor="end")
    bottom = top + row_h * len(METRICS)
    for tick in (-0.16, -0.12, -0.08, -0.04):
        s.path([(sx(tick), top - 6), (sx(tick), bottom)], c["hair"], sw=1)
    for i in range(1, len(METRICS)):
        y = top + row_h * i
        s.path([(card_x0 + 16, y), (x1, y)], c["hair"], sw=1)
    s.path([(x1, top - 6), (x1, bottom)], c["series"]["T0"], sw=1.5)
    for tick in (-0.16, -0.12, -0.08, -0.04, 0.0):
        s.text(sx(tick), bottom + 18, signed(tick, 2) if tick else "0", 10.5, c["ink3"], anchor="middle", tabular=True)
    s.text((x0 + x1) / 2, bottom + 36, "\u0394 BPB vs Standard Transformer  (further left is better)", 11, c["ink2"], anchor="middle")
    for i, (key, label) in enumerate(METRICS):
        mid = top + row_h * i + row_h / 2
        s.text(card_x0 + 16, mid - 3, label, 13, c["ink"], 600, max_w=x0 - card_x0 - 40)
        s.text(card_x0 + 16, mid + 14, f"{t0[key]:.4f} \u2192 {best[key]:.4f}", 11, c["ink3"], tabular=True)
        for j, m in enumerate(("C0", "C4", "C5")):
            est, lo, hi = BOOTSTRAP[m][key]
            y = mid + (j - 1) * 15
            col = c["series"][m]
            s.path([(sx(lo), y), (sx(hi), y)], col, sw=1.8, cap="round")
            s.circle(sx(est), y, 4.5, col)
            if m == "C5":
                s.text(sx(hi) + 9, y + 4, signed(est, 4), 11, c["ink2"], 500, tabular=True, halo=c["card"])

    # ---- Right: headline deltas -------------------------------------------
    rx0, rx1 = 640, 958
    panel(s, rx0, py0, rx1 - rx0, py1 - py0, NAMES["C5"])
    s.text(rx0 + 16, 151, "Relative change vs Standard Transformer", 12, c["ink2"], max_w=rx1 - rx0 - 32)
    rows = [(f"{label} BPB", key) for key, label in METRICS] + [("Inference FLOPs / token", "flops")]
    n = len(rows)
    gap = 7.5
    h = (card_y1 - card_y0 - gap * (n - 1)) / n
    for i, (label, key) in enumerate(rows):
        y = card_y0 + i * (h + gap)
        s.rect(rx0 + 14, y, rx1 - rx0 - 28, h, c["card"], rx=4)
        s.rect(rx0 + 14, y + 10, 3, h - 20, c["blue"], rx=1.5)
        pct = (best[key] - t0[key]) / t0[key] * 100
        s.text(rx0 + 32, y + h / 2 + 8, f"{signed(pct, 2)}%", 22, c["ink"], 700)
        if key == "flops":
            detail = f"{t0[key] / 1e6:.1f}M \u2192 {best[key] / 1e6:.1f}M"
        else:
            detail = f"{t0[key]:.4f} \u2192 {best[key]:.4f}"
        s.text(rx0 + 138, y + h / 2 - 3, label, 12, c["ink2"], 600, max_w=rx1 - rx0 - 138 - 22)
        s.text(rx0 + 138, y + h / 2 + 14, detail, 11, c["ink3"], tabular=True)
    return s.render()


# ---------------------------------------------------------------------------
# Figure 4: learning curves at equal tokens and equal wall-clock time
# ---------------------------------------------------------------------------


def build_learning_curves(theme: str) -> str:
    W, H = 1000, 600
    tokens = SUMMARY["T0"]["tokens"] / 1e6
    title = f"Learning Curves: Equal Tokens vs Equal GPU Wall-Clock Time ({tokens:.1f}M Tokens)"
    s = Svg("curves", W, H, theme, title,
            "Validation bits per byte on the fixed probe for the Standard Transformer and three Kora "
            "variants, plotted against training tokens and against synchronized GPU wall-clock time.")
    c = s.c
    t_eq = CURVES["T0"][-1][2]
    header(s, title,
           "Fixed validation probe at every 5% of training. "
           "Lower is better; values between probes are interpolated.")
    stage(s, 24, 84, W - 48, H - 130)
    footer(s, source_note("summary.json"))
    legend_row(s, 42, 111, ORDER)

    y_lo, y_hi = 0.95, 1.60
    panels = (
        (42, "Equal training tokens", f"{tokens:.1f}M tokens each", 1, 0.0, SUMMARY["T0"]["tokens"],
         [(v * 1e6, f"{v}M" if v else "0") for v in (0, 25, 50, 75, 100, 125)], "Training tokens"),
        (510, "Equal GPU wall-clock time", "same GPU and clock", 2, 0.0, 720.0,
         [(v, str(v)) for v in range(0, 701, 100)], "GPU wall-clock time (s)"),
    )
    for px, ptitle, meta, xi, d0, d1, ticks, xlabel in panels:
        pw = 448
        panel(s, px, 124, pw, 414, ptitle, meta)
        kx0, ky0, kx1, ky1 = px + 14, 162, px + pw - 14, 524
        s.rect(kx0, ky0, kx1 - kx0, ky1 - ky0, c["card"], rx=4)
        x0, x1, y0, y1 = kx0 + 46, kx1 - 56, ky0 + 26, ky1 - 44
        sx, sy = lin(d0, d1, x0, x1), lin(y_lo, y_hi, y1, y0)
        s.text(x0 - 40, ky0 + 17, "Validation BPB", 10.5, c["ink3"])
        for v in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6):
            s.path([(x0, sy(v)), (x1, sy(v))], c["hair"], sw=1)
            s.text(x0 - 8, sy(v) + 3.5, f"{v:.2f}", 10.5, c["ink3"], anchor="end", tabular=True)
        s.path([(x0, y1), (x1, y1)], c["axis"], sw=1)
        for v, lab in ticks:
            s.path([(sx(v), y1), (sx(v), y1 + 4)], c["axis"], sw=1)
            s.text(sx(v), y1 + 17, lab, 10.5, c["ink3"], anchor="middle", tabular=True)
        s.text((x0 + x1) / 2, y1 + 35, xlabel, 11, c["ink2"], anchor="middle")

        clip = s.clip(x0, y0 - 1, x1 - x0 + 1, y1 - y0 + 1)
        snap = (632, 196, 884, 298)   # snapshot card at the equal-time line
        if xi == 2:
            # Equal wall-clock: the Transformer finished all of its tokens at t_eq.
            s.path([(sx(t_eq), snap[3]), (sx(t_eq), y1)], c["ink3"], sw=1.3, dash="5 4")
            s.text(sx(t_eq) + 6, y1 - 7, f"{t_eq:.1f} s", 10.5, c["ink2"], 600, tabular=True)
        s.open_group(clip)
        for k in ("C0", "C4", "T0", "C5"):
            pts = [(sx(x), sy(v)) for x, v in enter_from_top([(p[xi], p[3]) for p in CURVES[k][1:]], y_hi)]
            s.path(pts, c["series"][k], sw=2.5 if k == "C5" else 2.0, join="round", cap="round")
        s.close_group()

        # End labels with leaders, nudged apart when ends crowd together.
        ends = [k for k in ORDER if not (xi == 2 and k == "T0")]
        placed = sorted(((sy(CURVES[k][-1][3]), k) for k in ends), reverse=True)
        last = None
        for y_true, k in placed:
            y_lab = y_true if last is None else min(y_true, last - 13)
            last = y_lab
            x_end = sx(CURVES[k][-1][xi])
            col = c["series"][k]
            s.circle(x_end, y_true, 3.2, col)
            s.path([(x_end + 4, y_true), (x1 + 6, y_true), (x1 + 12, y_lab)], col, sw=1, join="round")
            s.text(x1 + 15, y_lab + 3.5, f"{CURVES[k][-1][3]:.4f}", 10.5, c["ink2"], 600 if k in ("T0", "C5") else 400, tabular=True)

        if xi == 2:
            # The Transformer's curve ends where it finished; the card lists every
            # model's probe value interpolated at that moment, best first.
            s.circle(sx(t_eq), sy(CURVES["T0"][-1][3]), 3.2, c["series"]["T0"])
            bx0, by0, bx1, by1 = snap
            s.rect(bx0, by0, bx1 - bx0, by1 - by0, c["card"], c["axis"], sw=1, rx=4)
            s.text(bx0 + 12, by0 + 19, f"At {t_eq:.1f} s: the Transformer finishes", 11, c["ink"], 600,
                   max_w=bx1 - bx0 - 24)
            values = sorted((interp(CURVES[k], 2, t_eq), k) for k in ORDER)
            for i, (v, k) in enumerate(values):
                y = by0 + 39 + i * 16
                strong = k in ("T0", "C5")
                s.circle(bx0 + 16, y - 4, 4, c["series"][k])
                s.text(bx0 + 27, y, NAMES[k], 11, c["ink2"] if strong else c["ink3"], 600 if strong else 400,
                       max_w=bx1 - bx0 - 90)
                s.text(bx1 - 12, y, f"{v:.4f}", 11, c["ink"] if strong else c["ink3"], 600 if strong else 400,
                       anchor="end", tabular=True)
    return s.render()


# ---------------------------------------------------------------------------
# Verification and entry point
# ---------------------------------------------------------------------------


def verify() -> int:
    """Re-read the benchmark JSON and compare every embedded value exactly."""
    summary = json.loads((BENCH / "summary.json").read_text(encoding="utf-8"))
    boot = json.loads((BENCH / "bootstrap.json").read_text(encoding="utf-8"))
    bad = []
    for k, run in RUNS.items():
        r = summary[run]
        want = {
            "mix": r["weighted_bpb"],
            "code": r["domains"]["code"]["bpb"],
            "wiki": r["domains"]["wiki"]["bpb"],
            "rare": r["rare_bpb"],
            "params": r["cost"]["params"],
            "flops": r["cost"]["matrix_plus_conv_token"],
            "layers": r["cost"]["logical_layers"],
            "seconds": r["train"]["seconds"],
            "tokens": r["train"]["tokens"],
        }
        for field, value in want.items():
            if SUMMARY[k][field] != value:
                bad.append(f"SUMMARY[{k}][{field}] = {SUMMARY[k][field]!r}, JSON has {value!r}")
        probes = tuple((p["step"], p["tokens"], p["seconds"], p["mix_bpb"]) for p in r["train"]["validation"])
        if CURVES[k] != probes:
            bad.append(f"CURVES[{k}] differs from train.validation")
        if k != "T0":
            comp = boot["comparisons"][f"{run}_minus_T0"]
            for field, (stratum, metric) in {
                "mix": ("weighted", "bpb"),
                "code": ("code", "bpb"),
                "wiki": ("wiki", "bpb"),
                "rare": ("weighted", "rare_bpb"),
            }.items():
                e = comp[stratum][metric]
                if BOOTSTRAP[k][field] != (e["delta"], e["ci95"][0], e["ci95"][1]):
                    bad.append(f"BOOTSTRAP[{k}][{field}] differs from bootstrap.json")
    if boot["draws"] != BOOTSTRAP_DRAWS:
        bad.append("BOOTSTRAP_DRAWS differs from bootstrap.json")
    for line in bad:
        print("MISMATCH", line)
    print("verify:", "OK, every embedded value matches" if not bad else f"{len(bad)} mismatches")
    return 1 if bad else 0


FIGURES = {
    "kora_architecture": build_architecture,
    "kora_block_anatomy": build_block_anatomy,
    "kora_vs_transformer": build_vs_transformer,
    "kora_learning_curves": build_learning_curves,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--verify", action="store_true", help="check embedded data against the benchmark JSON")
    args = parser.parse_args()
    if args.verify and verify():
        return 1
    for name, build in FIGURES.items():
        for theme in ("light", "dark"):
            (OUT / f"{name}_{theme}.svg").write_text(build(theme), encoding="utf-8", newline="\n")
    print(f"wrote {2 * len(FIGURES)} SVG files to {OUT.name}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
