"""Minimalist Cartesia/monograph-style architectural SVGs for Kora v3.0 core mechanisms.

Exports:
    build_v30_decoder_block(theme, svg_cls=None) -> str
    build_tri_memory_mechanics(theme, svg_cls=None) -> str
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

MONO = "'JetBrains Mono', 'Cascadia Mono', 'SF Mono', Menlo, Consolas, ui-monospace, monospace"

THEMES = {
    "dark": {
        "bg": "#0D1117",
        "card": "#131922",
        "card_back1": "#10151D",
        "card_back2": "#0E131A",
        "pill": "#161B22",
        "stroke": "#C9D1D9",
        "stroke_mid": "#6E7681",
        "stroke_back1": "#484F58",
        "stroke_back2": "#30363D",
        "text": "#E6EDF3",
        "muted": "#8B949E",
        "arrow": "#8B949E",
        "amber": "#D98C52",
        "amber_fill": "#1E1713",
        "blue": "#79A8E8",
        "blue_fill": "#131C28",
        "green": "#5BB88A",
        "green_fill": "#111E1A",
        "violet": "#9E97D9",
        "violet_fill": "#171724",
    },
    "light": {
        "bg": "#FFFFFF",
        "card": "#F6F8FA",
        "card_back1": "#F0F3F6",
        "card_back2": "#EAEFF3",
        "pill": "#FFFFFF",
        "stroke": "#24292F",
        "stroke_mid": "#6E7781",
        "stroke_back1": "#8C959F",
        "stroke_back2": "#D0D7DE",
        "text": "#1F2328",
        "muted": "#57606A",
        "arrow": "#57606A",
        "amber": "#954713",
        "amber_fill": "#FBF4EE",
        "blue": "#2563A8",
        "blue_fill": "#F2F6FC",
        "green": "#1A754E",
        "green_fill": "#EFF7F3",
        "violet": "#5E52A8",
        "violet_fill": "#F4F3FA",
    },
}

DECODER_BLOCK_DESC = (
    "Minimalist monograph schematic of the Kora v3.0 sparse decoder stack (14 layers at 510M-A160M, "
    "12 layers at 103.8M-A56.6M). Concrete bottom tokens feed Embedding plus O(1) SkipHashEngram "
    "(8 n-gram hash tables at L1 and L10) into a stacked block frame containing CanonConv to GQA "
    "with Layer-0 V0 value residual, two-stream mHC2 residual mixing (x0 syntax and x1 semantic) "
    "with RMSNorm, parallel shared ReLU-squared FFN and sparse Top-2 of 24 ReLU-squared MoE "
    "(160M active of 510M stored), and SharedSemBank plus DepthRoute hooks, exiting into Linear "
    "plus DualCopyDoc pointer mixture and softmax."
)

TRI_MEMORY_DESC = (
    "Minimalist monograph schematic showing Kora Tri-Memory operating on a concrete code sequence "
    "(def _kora ... _return _kora). Three orthogonal memory timescales rise into the output head: "
    "left, SkipHashEngram hashes local n-grams (_return, _kora) via 8 static O(1) tables at L1 and L10; "
    "center, SharedSemBank addresses 64x64 LatinXOR product keys (cured to 64/64 active keys in Kora v3.0) "
    "for parametric concepts across L3, L7 and L10; right, DualCopyDoc uses two BOS-reset Witness heads "
    "to point directly back to the earlier _kora token for verbatim in-context copying, merged with "
    "P_vocab through detached ConfidenceGuard via (1 - lambda) P_vocab + lambda P_copy."
)


def _header(w: int, h: int, title_id: str, desc_id: str, title: str, desc: str, c: dict[str, str]) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="{title_id} {desc_id}">',
        f'<title id="{title_id}">{escape(title)}</title>',
        f'<desc id="{desc_id}">{escape(desc)}</desc>',
        "<defs>",
        f'  <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["arrow"]}"/>',
        "  </marker>",
        f'  <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["blue"]}"/>',
        "  </marker>",
        f'  <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["amber"]}"/>',
        "  </marker>",
        f'  <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["green"]}"/>',
        "  </marker>",
        f'  <marker id="arr-violet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["violet"]}"/>',
        "  </marker>",
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{c["bg"]}"/>',
    ]


def _arch_caption(parts: list[str], c: dict[str, str], label: str) -> None:
    parts.append(
        f'<text x="28" y="21" font-family="{MONO}" font-size="12" font-weight="500" '
        f'fill="{c["muted"]}">{escape(label)}</text>'
    )


def _arch_legend(
    parts: list[str], c: dict[str, str], y: float, entries: tuple[tuple[str, str], ...], cx: float = 520,
) -> None:
    """Center the key using the cell width of the 11px monospace labels."""
    gap = 28
    widths = [16 + len(label) * 11 * 0.60 for _, label in entries]
    x = cx - (sum(widths) + gap * (len(entries) - 1)) / 2
    parts.append(
        f'<line x1="28" y1="{y - 23}" x2="{2 * cx - 28}" y2="{y - 23}" '
        f'stroke="{c["stroke_back2"]}" stroke-width="1"/>'
    )
    for (color, label), width in zip(entries, widths):
        parts.append(f'<rect x="{x:.1f}" y="{y - 7}" width="10" height="7" rx="3" fill="{c[color]}"/>')
        parts.append(
            f'<text x="{x + 16:.1f}" y="{y}" font-family="{MONO}" '
            f'font-size="11.0" fill="{c["muted"]}">{escape(label)}</text>'
        )
        x += width + gap


def _pill(
    parts: list[str],
    c: dict[str, str],
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    stroke: str | None = None,
    fill: str | None = None,
    txt_color: str | None = None,
    rx: float = 11,
    fs: float = 14,
    fw: int = 500,
    sub: str | None = None,
    dash: str | None = None,
) -> None:
    st = stroke or c["stroke"]
    fl = fill or c["pill"]
    tc = txt_color or c["text"]
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
        f'fill="{fl}" stroke="{st}" stroke-width="1.35"{dash_attr}/>'
    )
    cx0 = x + w / 2
    if sub:
        parts.append(
            f'<text x="{cx0:.1f}" y="{y + h/2 - 3:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="{fs}" font-weight="{fw}" fill="{tc}">{escape(label)}</text>'
        )
        parts.append(
            f'<text x="{cx0:.1f}" y="{y + h/2 + 14:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="11" font-weight="400" fill="{c["muted"]}">{escape(sub)}</text>'
        )
    else:
        parts.append(
            f'<text x="{cx0:.1f}" y="{y + h/2 + fs * 0.36:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="{fs}" font-weight="{fw}" fill="{tc}">{escape(label)}</text>'
        )


def _leader(
    parts: list[str],
    c: dict[str, str],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str,
    color: str,
    *,
    sub: str | None = None,
    align: str = "start",
    dot_color: str | None = None,
) -> None:
    dc = dot_color or color
    parts.append(
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{c["stroke_mid"]}" stroke-width="1.1"/>'
    )
    parts.append(f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="3.3" fill="{dc}"/>')
    tx = x2 + 12 if align == "start" else x2 - 12
    parts.append(
        f'<text x="{tx:.1f}" y="{y2 + 5:.1f}" text-anchor="{align}" '
        f'font-family="{MONO}" font-size="15" font-weight="500" fill="{color}">{escape(label)}</text>'
    )
    if sub:
        parts.append(
            f'<text x="{tx:.1f}" y="{y2 + 23:.1f}" text-anchor="{align}" '
            f'font-family="{MONO}" font-size="11.5" font-weight="400" fill="{c["muted"]}">{escape(sub)}</text>'
        )


def build_v30_decoder_block(theme: str, svg_cls=None) -> str:
    """Build minimalist Cartesia-style Kora v3.0 sparse decoder stack diagram."""
    c = THEMES[theme]
    W, H = 1040, 742
    parts = _header(
        W,
        H,
        f"kora-v30-decoder-title-{theme}",
        f"kora-v30-decoder-desc-{theme}",
        "Kora v3.0 sparse decoder block",
        DECODER_BLOCK_DESC,
        c,
    )

    _arch_caption(parts, c, "Kora v3.0 · Sparse decoder block · 14 layers, 160M active parameters")
    cx = 510

    # Top Output Pill
    _pill(parts, c, cx - 175, 40, 350, 42, "Linear + DualCopyDoc + softmax", rx=13, fs=14)
    _leader(parts, c, cx + 175, 61, cx + 258, 50, "Pointer copy mix", c["amber"], sub="(1 - λ) P_vocab + λ P_copy")

    # Stacked ×14 Kora Block (3 offset depth frames)
    bx, by, bw, bh = cx - 210, 128, 420, 354
    parts.append(
        f'<rect x="{bx + 20}" y="{by - 16}" width="{bw}" height="{bh}" rx="20" '
        f'fill="{c["card_back2"]}" stroke="{c["stroke_back2"]}" stroke-width="1.2"/>'
    )
    parts.append(
        f'<rect x="{bx + 10}" y="{by - 8}" width="{bw}" height="{bh}" rx="20" '
        f'fill="{c["card_back1"]}" stroke="{c["stroke_back1"]}" stroke-width="1.25"/>'
    )
    parts.append(
        f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="20" '
        f'fill="{c["card"]}" stroke="{c["stroke"]}" stroke-width="1.4"/>'
    )
    parts.append(
        f'<text x="{bx + bw + 30}" y="{by - 2}" font-family="{MONO}" '
        f'font-size="14.5" font-weight="500" fill="{c["muted"]}">×14</text>'
    )

    # Exit arrow from block top to Output Pill
    parts.append(f'<line x1="{cx}" y1="128" x2="{cx}" y2="88" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')

    # Entry arrow into block
    parts.append(f'<line x1="{cx}" y1="512" x2="{cx}" y2="452" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')

    # Attention Sub-block (calm monochrome pill, subtle blue accent only on focus!)
    _pill(parts, c, cx - 145, 406, 290, 40, "CanonConv -> GQA + V0", stroke=c["stroke"], fill=c["pill"], rx=11, fs=13.5)
    parts.append(f'<line x1="{cx}" y1="406" x2="{cx}" y2="386" stroke="{c["arrow"]}" stroke-width="1.35" marker-end="url(#arr)"/>')
    _pill(parts, c, cx - 145, 346, 290, 34, "mHC2 mix & RMSNorm", stroke=c["stroke_mid"], rx=10, fs=13)

    # Two-stream residual skips around Attention (neutral + muted blue)
    rx1, rx2 = cx + 172, cx + 182
    parts.append(
        f'<path d="M {cx} 462 L {rx1} 462 L {rx1} 363 L {cx + 151} 363" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 469 L {rx2} 469 L {rx2} 356 L {cx + 151} 356" '
        f'fill="none" stroke="{c["blue"]}" stroke-width="1.25" stroke-dasharray="4 3"/>'
    )

    # Split from Attn norm into Parallel Shared FFN + Top-2 MoE
    parts.append(f'<line x1="{cx}" y1="346" x2="{cx}" y2="326" stroke="{c["arrow"]}" stroke-width="1.3"/>')
    parts.append(
        f'<path d="M {cx} 326 L {cx - 78} 326 L {cx - 78} 314" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 326 L {cx + 76} 326 L {cx + 76} 314" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.25" marker-end="url(#arr-amber)"/>'
    )

    _pill(parts, c, cx - 148, 258, 140, 50, "Shared FFN", rx=11, fs=13, sub="ReLU² dense")
    _pill(parts, c, cx + 4, 258, 144, 50, "Top-2 MoE", stroke=c["amber"], fill=c["amber_fill"], rx=11, fs=13, sub="2 of 24 · ReLU²")

    parts.append(
        f'<path d="M {cx - 78} 258 L {cx - 78} 245 L {cx} 245 L {cx} 235" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx + 76} 258 L {cx + 76} 245 L {cx} 245" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.25"/>'
    )

    # Top mHC2 mix & norm
    _pill(parts, c, cx - 145, 195, 290, 34, "mHC2 mix & RMSNorm", stroke=c["stroke_mid"], rx=10, fs=13)
    parts.append(
        f'<path d="M {cx} 334 L {rx1} 334 L {rx1} 212 L {cx + 151} 212" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 340 L {rx2} 340 L {rx2} 205 L {cx + 151} 205" '
        f'fill="none" stroke="{c["blue"]}" stroke-width="1.25" stroke-dasharray="4 3"/>'
    )

    # Clean fork into SharedSemBank & DepthRoute, then merge cleanly into top exit
    parts.append(f'<line x1="{cx}" y1="195" x2="{cx}" y2="184" stroke="{c["arrow"]}" stroke-width="1.25"/>')
    parts.append(
        f'<path d="M {cx} 184 L {cx - 76} 184 L {cx - 76} 176" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.2" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 184 L {cx + 76} 184 L {cx + 76} 176" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.2" marker-end="url(#arr)"/>'
    )
    _pill(parts, c, cx - 145, 144, 138, 28, "SharedSemBank", stroke=c["green"], fill=c["green_fill"], rx=9, fs=11.5)
    _pill(parts, c, cx + 7, 144, 138, 28, "DepthRoute", stroke=c["stroke_mid"], fill=c["pill"], rx=9, fs=11.5)
    parts.append(f'<path d="M {cx - 76} 144 L {cx - 76} 135 L {cx} 135" fill="none" stroke="{c["arrow"]}" stroke-width="1.2"/>')
    parts.append(f'<path d="M {cx + 76} 144 L {cx + 76} 135 L {cx} 135" fill="none" stroke="{c["arrow"]}" stroke-width="1.2"/>')

    # Left & Right Callouts (neutral-first, calm GitHub Primer accents)
    _leader(parts, c, bx, 158, bx - 48, 146, "Memory hooks", c["text"], sub="SemBank + DepthRoute", align="end", dot_color=c["green"])
    _leader(parts, c, bx, 283, bx - 48, 283, "Sparse compute", c["amber"], sub="160M active / 510M", align="end")
    _leader(parts, c, bx, 426, bx - 48, 432, "Local + global", c["text"], sub="4-tap Canon · QK-Norm", align="end", dot_color=c["stroke"])

    _leader(parts, c, bx + bw, 212, bx + bw + 56, 212, "2-stream mHC2", c["blue"], sub="x₀ syntax · x₁ semantic", align="start")
    _leader(parts, c, bx + bw + 10, 334, bx + bw + 56, 350, "Kora v3.0 block", c["text"], sub="0-cost training loop", align="start")

    # Embedding + SkipHashEngram
    _pill(parts, c, cx - 155, 512, 310, 38, "Embedding + SkipHashEngram", stroke=c["stroke"], fill=c["pill"], rx=12, fs=13.5)
    _leader(parts, c, cx + 155, 531, cx + 258, 531, "O(1) n-gram hash", c["text"], sub="8 tables · L1 & L10", dot_color=c["green"])

    # Concrete tokens at bottom
    toks = [("def", False), ("_fib", True), ("(n):", True), ("...", False)]
    tws = [68, 76, 76, 56]
    gap = 10
    total_w = sum(tws) + gap * (len(toks) - 1)
    tx = cx - total_w / 2
    ty = 590
    for (tok, hi), tw in zip(toks, tws):
        st = c["green"] if hi else c["stroke_mid"]
        fl = c["green_fill"] if hi else c["pill"]
        tc = c["text"] if hi else c["muted"]
        _pill(parts, c, tx, ty, tw, 40, tok, stroke=st, fill=fl, txt_color=tc, rx=10, fs=15)
        parts.append(
            f'<line x1="{tx + tw/2:.1f}" y1="{ty}" x2="{tx + tw/2:.1f}" y2="{ty - 32}" '
            f'stroke="{c["arrow"]}" stroke-width="1.3" marker-end="url(#arr)"/>'
        )
        if tok == "_fib":
            _leader(parts, c, tx + tw / 2, ty + 40, tx + tw / 2 + 86, ty + 74, "hashed as 2–3-grams", c["green"], align="start")
        tx += tw + gap

    _arch_legend(parts, c, H - 18, (
        ("stroke", "Trunk, norms & FFN"),
        ("blue", "2-stream mHC2 residual"),
        ("amber", "Sparse Top-2 MoE & CopyDoc"),
        ("green", "Memory hooks (Engram & SemBank)"),
    ))
    parts.append("</svg>")
    return "\n".join(parts)


def build_tri_memory_mechanics(theme: str, svg_cls=None) -> str:
    """Build minimalist Cartesia-style Kora Tri-Memory mechanics diagram on a concrete sequence."""
    c = THEMES[theme]
    W, H = 1040, 712
    parts = _header(
        W,
        H,
        f"kora-tri-memory-title-{theme}",
        f"kora-tri-memory-desc-{theme}",
        "How Kora Tri-Memory works",
        TRI_MEMORY_DESC,
        c,
    )

    _arch_caption(parts, c, "Kora Tri-Memory · How three memory paths predict the next token")
    cx = 520

    # --- Top Output Synthesis Pill ---
    _pill(parts, c, cx - 205, 42, 410, 44, "(1 - λ) · P_vocab  +  λ · P_copy", rx=13, fs=14.5)
    _leader(parts, c, cx + 205, 64, cx + 278, 52, "ConfidenceGuard", c["amber"], sub="gates λ by LM certainty")
    _leader(parts, c, cx - 205, 64, cx - 278, 52, "Next-token mix", c["text"], sub="tied LM + pointer copy", align="end")

    # --- Three Airy Orthogonal Memory Columns ---
    # Col 1 (Left): SkipHashEngram (x_center = 215)
    # Col 2 (Center): SharedSemBank (x_center = 520)
    # Col 3 (Right): DualCopyDoc (x_center = 825)
    c1, c2, c3 = 220, 520, 820

    # Outer minimalist rounded frames for the 3 memory mechanisms (y=170..410)
    # Column 1: Static Lexical (SkipHashEngram — neutral card, subtle sage pill)
    parts.append(
        f'<rect x="{c1 - 125}" y="180" width="250" height="220" rx="18" '
        f'fill="{c["card"]}" stroke="{c["stroke_mid"]}" stroke-width="1.35"/>'
    )
    parts.append(
        f'<text x="{c1}" y="210" text-anchor="middle" font-family="{MONO}" '
        f'font-size="14" font-weight="600" fill="{c["text"]}">SkipHashEngram</text>'
    )
    parts.append(
        f'<text x="{c1}" y="229" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11.5" fill="{c["muted"]}">Static lexical · O(1)</text>'
    )
    _pill(parts, c, c1 - 98, 250, 196, 42, "8 hash heads", stroke=c["green"], fill=c["green_fill"], rx=10, fs=12.5, sub="3 bi · 3 tri · 2 skip")
    parts.append(f'<line x1="{c1}" y1="322" x2="{c1}" y2="298" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>')
    _pill(parts, c, c1 - 98, 322, 196, 42, "Table lookup", stroke=c["stroke_mid"], rx=10, fs=12.5, sub="L1 & L10 · zero attn")
    parts.append(
        f'<text x="{c1}" y="387" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11" fill="{c["muted"]}">{escape("idioms & local syntax")}</text>'
    )

    # Column 2: Parametric Semantic (SharedSemBank — neutral card, calm blue pill)
    parts.append(
        f'<rect x="{c2 - 130}" y="180" width="260" height="220" rx="18" '
        f'fill="{c["card"]}" stroke="{c["stroke_mid"]}" stroke-width="1.35"/>'
    )
    parts.append(
        f'<text x="{c2}" y="210" text-anchor="middle" font-family="{MONO}" '
        f'font-size="14" font-weight="600" fill="{c["text"]}">SharedSemBank</text>'
    )
    parts.append(
        f'<text x="{c2}" y="229" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11.5" fill="{c["muted"]}">Parametric · LatinXOR</text>'
    )
    _pill(parts, c, c2 - 102, 250, 204, 42, "Top-4 weighted read", stroke=c["blue"], fill=c["blue_fill"], rx=10, fs=12.5, sub="shared L3 · L7 · L10")
    parts.append(f'<line x1="{c2}" y1="322" x2="{c2}" y2="298" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>')
    _pill(parts, c, c2 - 102, 322, 204, 42, "64 × 64 product keys", stroke=c["stroke_mid"], rx=10, fs=12.5, sub="4,096 slots · 2×64 cost")
    parts.append(
        f'<text x="{c2}" y="387" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11" fill="{c["blue"]}">v3.0 · 64/64 active keys</text>'
    )

    # Column 3: Dynamic Context Copy (DualCopyDoc — amber focal accent)
    parts.append(
        f'<rect x="{c3 - 125}" y="180" width="250" height="220" rx="18" '
        f'fill="{c["card"]}" stroke="{c["amber"]}" stroke-width="1.35"/>'
    )
    parts.append(
        f'<text x="{c3}" y="210" text-anchor="middle" font-family="{MONO}" '
        f'font-size="14" font-weight="600" fill="{c["amber"]}">DualCopyDoc</text>'
    )
    parts.append(
        f'<text x="{c3}" y="229" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11.5" fill="{c["muted"]}">Dynamic copy · O(T)</text>'
    )
    _pill(parts, c, c3 - 98, 250, 196, 42, "P_copy + gate λ", stroke=c["amber"], fill=c["amber_fill"], rx=10, fs=12.5, sub="detached ConfidenceGuard")
    parts.append(f'<line x1="{c3}" y1="322" x2="{c3}" y2="298" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>')
    _pill(parts, c, c3 - 98, 322, 196, 42, "2 Witness heads", stroke=c["stroke_mid"], rx=10, fs=12.5, sub="BOS-isolated · 0.0 leak")
    parts.append(
        f'<text x="{c3}" y="387" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11" fill="{c["muted"]}">{escape("verbatim names & code")}</text>'
    )

    # --- Clean Converging Connectors into Top Output Pill ---
    # Left & Center enrich trunk -> P_vocab; Right feeds P_copy directly!
    parts.append(
        f'<path d="M {c1} 180 L {c1} 130 L {cx - 90} 130 L {cx - 90} 92" '
        f'fill="none" stroke="{c["green"]}" stroke-width="1.35" marker-end="url(#arr-green)"/>'
    )
    parts.append(
        f'<path d="M {c2} 180 L {c2} 130 L {cx - 90} 130" '
        f'fill="none" stroke="{c["blue"]}" stroke-width="1.35"/>'
    )
    parts.append(
        f'<text x="{(c1 + cx - 90)/2:.1f}" y="118" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11.5" fill="{c["muted"]}">{escape("enrich trunk -> P_vocab")}</text>'
    )
    parts.append(
        f'<path d="M {c3} 180 L {c3} 130 L {cx + 110} 130 L {cx + 110} 92" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.4" marker-end="url(#arr-amber)"/>'
    )
    parts.append(
        f'<text x="{(c3 + cx + 110)/2:.1f}" y="121" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11.5" fill="{c["amber"]}">direct P_copy</text>'
    )

    # --- Concrete Live Token Sequence at Bottom ---
    # [def] [_kora] [...] [_return] [_kora?]
    toks = [
        ("def", "plain", 66),
        ("_kora", "amber", 84),
        ("...", "plain", 58),
        ("_return", "green", 98),
        ("_kora", "amber_dash", 84),
    ]
    gap = 12
    total_w = sum(w for _, _, w in toks) + gap * (len(toks) - 1)
    tx = cx - total_w / 2
    ty = 520
    centers = {}
    for idx, (tok, kind, tw) in enumerate(toks):
        centers[idx] = tx + tw / 2
        if kind == "amber":
            _pill(parts, c, tx, ty, tw, 42, tok, stroke=c["amber"], fill=c["amber_fill"], rx=10, fs=15)
        elif kind == "amber_dash":
            _pill(parts, c, tx, ty, tw, 42, tok, stroke=c["amber"], fill=c["amber_fill"], rx=10, fs=15, dash="5 3")
        elif kind == "green":
            _pill(parts, c, tx, ty, tw, 42, tok, stroke=c["green"], fill=c["green_fill"], rx=10, fs=15)
        else:
            _pill(parts, c, tx, ty, tw, 42, tok, stroke=c["stroke_mid"], txt_color=c["muted"], rx=10, fs=15)
        tx += tw + gap

    # Clean visual arrows from live tokens into the 3 memory mechanisms!
    # 1. (_return, _kora) -> SkipHashEngram (left)
    parts.append(
        f'<path d="M {centers[3]:.1f} 520 L {centers[3]:.1f} 468 L {c1} 468 L {c1} 406" '
        f'fill="none" stroke="{c["green"]}" stroke-width="1.35" marker-end="url(#arr-green)"/>'
    )
    # 2. Current hidden state at _return -> SharedSemBank (center)
    parts.append(
        f'<path d="M {centers[3] + 18:.1f} 520 L {centers[3] + 18:.1f} 490 L {c2} 490 L {c2} 406" '
        f'fill="none" stroke="{c["blue"]}" stroke-width="1.35" marker-end="url(#arr-blue)"/>'
    )
    # 3. Verbatim copy arc from earlier [_kora] (idx 1) -> DualCopyDoc (right) -> predicts [_kora] (idx 4)
    parts.append(
        f'<path d="M {centers[1]:.1f} 520 C {centers[1]:.1f} 430, {c3 - 40} 445, {c3} 406" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.45" stroke-dasharray="6 4" marker-end="url(#arr-amber)"/>'
    )

    # Bottom leader callouts into negative space (exact screenshot style!)
    _leader(parts, c, centers[1], ty + 42, centers[1] - 78, ty + 88, "earlier identifier", c["amber"], sub="copied verbatim by DualCopyDoc", align="end")
    _leader(parts, c, centers[3], ty + 42, centers[3], ty + 102, "local context", c["green"], sub="hashed + queried", align="start")
    _leader(parts, c, centers[4], ty + 42, centers[4] + 84, ty + 88, "predicted next token", c["text"], sub="high λ copy hit", align="start")

    _arch_legend(parts, c, H - 18, (
        ("stroke", "Context & mix"),
        ("green", "SkipHashEngram (static n-grams)"),
        ("blue", "SharedSemBank (parametric keys)"),
        ("amber", "DualCopyDoc (live verbatim copy)"),
    ))
    parts.append("</svg>")
    return "\n".join(parts)


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent
    for name, fn in (
        ("kora_v30_decoder_block", build_v30_decoder_block),
        ("kora_tri_memory_mechanics", build_tri_memory_mechanics),
    ):
        for t in ("light", "dark"):
            (out_dir / f"{name}_{t}.svg").write_text(fn(t), encoding="utf-8", newline="\n")
    print("Wrote 4 core minimalist SVGs.")
