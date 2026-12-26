"""Minimalist Cartesia/monograph-style architectural SVGs for Kora overview diagrams.

Exports:
    build_v27_architecture(theme, svg_cls=None) -> str
    build_v1_architecture(theme, v1_arch=None, svg_cls=None) -> str
    build_block_anatomy(theme, svg_cls=None) -> str
    build_v25_architecture(theme, svg_cls=None) -> str
"""

from __future__ import annotations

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

_DEFAULT_V1_ARCH = {
    "layers": 16,
    "d": 768,
    "q_heads": 12,
    "kv_heads": 4,
    "vocab": 32768,
    "ff": 2560,
    "context": 2048,
    "theta": 50000,
    "total_params": 189_108_388,
    "core_params": 180_453_668,
    "mtp_params": 8_654_720,
    "engram": ((262_144, 64), (131_072, 64)),
    "static_layers": (2, 12),
    "readers": (4, 8, 12),
    "taps": (0, 4, 8, 12),
    "kv_mib": 34.5,
    "main_flops_m": 395.2,
}

V27_ARCH_DESC = (
    "Minimalist monograph schematic of the Kora v2.7+ / v3.0-E flagship architecture (510M-A160M, 14 layers). "
    "Bottom concrete tokens feed Embedding plus SkipHashEngram (L1 and L10) and L0-L1 Dense Prelude (d_ff 3,168) "
    "into a stacked x12 Sparse MoE block (L2-L13, Shared FFN plus Top-2 of 24 ReLU-squared MoE, CanonConv to GQA "
    "with mHC2) with dot-callouts for SharedSemBank (L3, L7, L10; D1-D5 swap: +0.00356 Mix), DepthRoute (L0..L12), "
    "Wave 11 Sinkhorn (Reported PR 14.6 to 93.9), and Tri-SWA (18 snapshots, 5,287-5,368), converging through "
    "DepthBackout (3 tap weights + 1 stream-mix scalar) into Linear plus DualCopyDoc and softmax, with a dashed "
    "KoraFlash drafter."
)

V1_ARCH_DESC = (
    "Minimalist monograph schematic of Kora v1 (Kora-150M), a shipped 16-layer dense SwiGLU decoder (d=768, "
    "GQA 12/4, 2K context). Concrete tokens feed Embedding plus Static Engram (262,144 x 64 bigram and "
    "131,072 x 64 trigram) into a stacked x16 Dense SwiGLU decoder with SharedSemBank and DepthRoute, exiting "
    "into DualCopyDoc plus Joint MTP (k=1, RLVR HumanEval 92.3%, MBPP 93.8%) and softmax at 519 synthetic Q4 CPU."
)

BLOCK_ANATOMY_DESC = (
    "Minimalist side-by-side comparison of a Standard Transformer (xN) and Kora Sparse MoE (xN) processing the "
    "same bottom token sequence. Left shows 1-stream Embedding, Multi-head attention, Add and norm, Feed-forward, "
    "Add and norm, and Linear plus softmax. Right shows Embedding plus Engram, CanonConv to GQA plus V0, two-stream "
    "mHC2 mix and norm, parallel Shared FFN plus Top-2 MoE, SemBank and DepthRoute, and Linear plus DualCopyDoc "
    "and softmax."
)

V25_ARCH_DESC = (
    "Minimalist monograph schematic of the Kora v2.5 Wave 9 architecture. Concrete tokens feed Embedding plus "
    "SkipHashEngram N2 and L0-L1 Dense Prelude into a stacked x12 Sparse MoE trunk (10x CanonConv LR with "
    "approximately 48x lag energy reported, GQA plus mHC2, Shared FFN plus Top-2 MoE, NorMuon on memory) and "
    "DepthBackout G3 (3 tap weights + 1 stream-mix scalar) into Linear plus DualCopyDoc N4 (7.93x FlashDualCopyDoc) "
    "and softmax."
)


def _header(w: int, h: int, title_id: str, desc_id: str, title: str, desc: str, c: dict[str, str]) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="{title_id} {desc_id}">',
        f'<title id="{title_id}">{escape(title)}</title>',
        f'<desc id="{desc_id}">{escape(desc)}</desc>',
        "<defs>",
        '  <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["arrow"]}"/>',
        "  </marker>",
        '  <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["blue"]}"/>',
        "  </marker>",
        '  <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["amber"]}"/>',
        "  </marker>",
        '  <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["green"]}"/>',
        "  </marker>",
        '  <marker id="arr-violet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        f'    <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["violet"]}"/>',
        "  </marker>",
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{c["bg"]}"/>',
    ]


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
    fs: float = 14.5,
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
        f'font-family="{MONO}" font-size="{fs}" font-weight="500" fill="{color}">{escape(label)}</text>'
    )
    if sub:
        parts.append(
            f'<text x="{tx:.1f}" y="{y2 + 23:.1f}" text-anchor="{align}" '
            f'font-family="{MONO}" font-size="11.5" font-weight="400" fill="{c["muted"]}">{escape(sub)}</text>'
        )


def _stacked_frame(
    parts: list[str],
    c: dict[str, str],
    x: float,
    y: float,
    w: float,
    h: float,
    count_label: str,
    *,
    rx: float = 20,
    dx: float = 10,
    dy: float = 8,
) -> None:
    parts.append(
        f'<rect x="{x + 2 * dx:.1f}" y="{y - 2 * dy:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
        f'fill="{c["card_back2"]}" stroke="{c["stroke_back2"]}" stroke-width="1.2"/>'
    )
    parts.append(
        f'<rect x="{x + dx:.1f}" y="{y - dy:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
        f'fill="{c["card_back1"]}" stroke="{c["stroke_back1"]}" stroke-width="1.25"/>'
    )
    parts.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
        f'fill="{c["card"]}" stroke="{c["stroke"]}" stroke-width="1.4"/>'
    )
    parts.append(
        f'<text x="{x + w + 2 * dx + 10:.1f}" y="{y - 2:.1f}" font-family="{MONO}" '
        f'font-size="14.5" font-weight="500" fill="{c["muted"]}">{escape(count_label)}</text>'
    )


def _render_tokens(
    parts: list[str],
    c: dict[str, str],
    cx: float,
    ty: float,
    toks: list[tuple[str, str, float]],
    target_y: float,
    *,
    gap: float = 10,
    th: float = 38,
) -> dict[int, tuple[float, float]]:
    """Render concrete bottom token pills and upward arrows, returning {idx: (center_x, right_x)}."""
    total_w = sum(w for _, _, w in toks) + gap * (len(toks) - 1)
    tx = cx - total_w / 2
    geom: dict[int, tuple[float, float]] = {}
    for idx, (tok, kind, tw) in enumerate(toks):
        tcx = tx + tw / 2
        geom[idx] = (tcx, tx + tw)
        if kind == "amber":
            _pill(parts, c, tx, ty, tw, th, tok, stroke=c["amber"], fill=c["amber_fill"], rx=10, fs=14.5)
        elif kind == "dash":
            _pill(parts, c, tx, ty, tw, th, tok, stroke=c["stroke_mid"], fill=c["pill"], txt_color=c["muted"], rx=10, fs=14.5, dash="5 3")
        else:
            _pill(parts, c, tx, ty, tw, th, tok, stroke=c["stroke_mid"], txt_color=c["muted"], rx=10, fs=14.5)
        dash_attr = ' stroke-dasharray="4 3"' if kind == "dash" else ""
        parts.append(
            f'<line x1="{tcx:.1f}" y1="{ty:.1f}" x2="{tcx:.1f}" y2="{target_y:.1f}" '
            f'stroke="{c["arrow"]}" stroke-width="1.3"{dash_attr} marker-end="url(#arr)"/>'
        )
        tx += tw + gap
    return geom


def build_v27_architecture(theme: str, svg_cls=None) -> str:
    """Build minimalist Cartesia-style Kora v2.7+ / v3.0-E flagship overview diagram."""
    c = THEMES[theme]
    W, H = 1040, 680
    parts = _header(
        W,
        H,
        f"kora-v27-arch-title-{theme}",
        f"kora-v27-arch-desc-{theme}",
        "Kora v2.7+ / v3.0-E Flagship Architecture",
        V27_ARCH_DESC,
        c,
    )

    cx = 510

    # Top Output Pill
    _pill(parts, c, cx - 180, 32, 360, 42, "Linear + DualCopyDoc + softmax", rx=13, fs=13.5)
    parts.append(f'<line x1="{cx}" y1="94" x2="{cx}" y2="79" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')

    # DepthBackout Convergence Pill
    _pill(
        parts,
        c,
        cx - 184,
        94,
        368,
        46,
        "DepthBackout",
        stroke=c["stroke"],
        fill=c["pill"],
        rx=12,
        fs=13.5,
        sub="3 tap weights + 1 stream-mix scalar",
    )
    parts.append(f'<line x1="{cx}" y1="172" x2="{cx}" y2="145" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')

    # Stacked ×12 Sparse MoE Frame (L2-L13)
    bx, by, bw, bh = cx - 190, 172, 380, 196
    _stacked_frame(parts, c, bx, by, bw, bh, "×12")
    parts.append(
        f'<text x="{bx + 18}" y="{by + 25}" text-anchor="start" font-family="{MONO}" '
        f'font-size="12.5" font-weight="600" fill="{c["text"]}">Sparse MoE · L2–L13</text>'
    )
    parts.append(
        f'<text x="{bx + bw - 18}" y="{by + 25}" text-anchor="end" font-family="{MONO}" '
        f'font-size="11" fill="{c["muted"]}">14L · 510M-A160M</text>'
    )

    # Parallel Shared FFN + Top-2 MoE (warm amber focus on Top-2 MoE)
    _pill(parts, c, cx - 162, 228, 152, 48, "Shared FFN", rx=11, fs=13, sub="ReLU² · 1,440")
    _pill(
        parts,
        c,
        cx + 8,
        228,
        154,
        48,
        "Top-2 MoE",
        stroke=c["amber"],
        fill=c["amber_fill"],
        rx=11,
        fs=13,
        sub="2 of 24 · ReLU²",
    )

    # Fork from CanonConv -> Shared FFN & Top-2 MoE, then merge straight up through open center channel
    parts.append(f'<line x1="{cx}" y1="302" x2="{cx}" y2="288" stroke="{c["arrow"]}" stroke-width="1.3"/>')
    parts.append(
        f'<path d="M {cx} 288 L {cx - 86} 288 L {cx - 86} 281" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 288 L {cx + 85} 288 L {cx + 85} 281" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.25" marker-end="url(#arr-amber)"/>'
    )
    parts.append(
        f'<path d="M {cx - 86} 228 L {cx - 86} 214 L {cx} 214 L {cx} 178" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx + 85} 228 L {cx + 85} 214 L {cx} 214" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.25"/>'
    )

    # CanonConv -> GQA + mHC2
    _pill(
        parts,
        c,
        cx - 162,
        302,
        324,
        46,
        "CanonConv -> GQA 12/4 + mHC2",
        stroke=c["stroke"],
        fill=c["pill"],
        rx=11,
        fs=12.5,
        sub="QK-Norm · 50% Partial RoPE",
    )

    # L0-L1 Dense Prelude & Embedding + SkipHashEngram
    parts.append(f'<line x1="{cx}" y1="398" x2="{cx}" y2="373" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')
    _pill(
        parts,
        c,
        cx - 184,
        398,
        368,
        44,
        "L0–L1 Dense Prelude",
        stroke=c["stroke"],
        fill=c["pill"],
        rx=12,
        fs=13.5,
        sub="2× ReLU² (d_ff 3,168) · L0 tap",
    )
    parts.append(f'<line x1="{cx}" y1="470" x2="{cx}" y2="447" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')
    _pill(
        parts,
        c,
        cx - 194,
        470,
        388,
        44,
        "Embedding + SkipHashEngram",
        stroke=c["stroke"],
        fill=c["pill"],
        rx=12,
        fs=13,
        sub="L1 & L10 · 8 O(1) hash tables",
    )

    # Concrete tokens at bottom
    toks = [("def", "plain", 66), ("_fib", "amber", 76), ("(n):", "plain", 76), ("_x?", "dash", 68)]
    tgeom = _render_tokens(parts, c, cx, 556, toks, 519)

    # KoraFlash dashed sidecar & clean non-crossing routes
    kx, ky, kw, kh = 762, 446, 228, 54
    _pill(
        parts,
        c,
        kx,
        ky,
        kw,
        kh,
        "KoraFlash drafter",
        stroke=c["stroke_mid"],
        fill=c["card"],
        rx=12,
        fs=13,
        sub="6.89M · 2–8 draft tokens",
        dash="5 4",
    )
    parts.append(
        f'<path d="M {bx + bw} 342 L {kx + kw/2:.1f} 342 L {kx + kw/2:.1f} {ky - 5}" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.3" stroke-dasharray="5 4" marker-end="url(#arr)"/>'
    )
    draft_cx, draft_right = tgeom[3]
    parts.append(
        f'<path d="M {kx} {ky + kh/2:.1f} L {draft_right + 56:.1f} {ky + kh/2:.1f} '
        f'L {draft_right + 56:.1f} 575 L {draft_right + 6:.1f} 575" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.3" stroke-dasharray="5 4" marker-end="url(#arr)"/>'
    )

    # Clean Left & Right Dot-Leaders
    _leader(parts, c, cx - 180, 53, 270, 44, "Pointer copy mix", c["text"], sub="(1 - λ) P_vocab + λ P_copy", align="end", dot_color=c["amber"])
    _leader(parts, c, bx, 210, 270, 200, "SharedSemBank (L3·L7·L10)", c["green"], sub="D1–D5 swap: +0.00356 Mix", align="end")
    _leader(parts, c, bx, 316, 270, 316, "Sparse MoE (L2–L13)", c["amber"], sub="160M active / 510M stored", align="end")
    _leader(parts, c, cx - 194, 492, 270, 488, "Wave 11 Sinkhorn", c["text"], sub="Reported PR 14.6 → 93.9", align="end")

    _leader(parts, c, cx + 184, 117, 758, 112, "DepthRoute (L0..L12)", c["text"], sub="5 RMS taps -> DepthBackout", align="start")
    _leader(parts, c, bx + bw + 20, 260, 758, 260, "Tri-SWA · Wave 11", c["text"], sub="18 snapshots · 5,287–5,368", align="start")

    # Bottom token leaders
    _leader(parts, c, tgeom[1][0], 594, tgeom[1][0] - 78, 636, "hashed at L1 & L10", c["amber"], sub="SkipHashEngram 2..3-grams", align="end")
    _leader(parts, c, draft_cx, 594, draft_cx + 76, 636, "1-pass verified", c["text"], sub="exact rollback on reject", align="start")

    parts.append("</svg>")
    return "\n".join(parts)


def build_v1_architecture(theme: str, v1_arch: dict | None = None, svg_cls=None) -> str:
    """Build minimalist Cartesia-style Kora v1 (Kora-150M) dense SwiGLU architecture diagram."""
    if not isinstance(v1_arch, dict):
        v1_arch = _DEFAULT_V1_ARCH
    c = THEMES[theme]
    W, H = 1040, 680

    layers = int(v1_arch["layers"])
    d_model = int(v1_arch["d"])
    qh = int(v1_arch["q_heads"])
    kvh = int(v1_arch["kv_heads"])
    ff = int(v1_arch["ff"])
    vocab = int(v1_arch["vocab"])
    ctx = int(v1_arch["context"])
    theta_k = int(v1_arch["theta"]) // 1000
    total_m = float(v1_arch["total_params"]) / 1e6
    kv_mib = float(v1_arch["kv_mib"])
    flops_m = float(v1_arch["main_flops_m"])
    (bi_rows, bi_dim), (tri_rows, tri_dim) = v1_arch["engram"]
    s0, s1 = v1_arch["static_layers"]
    readers = ",".join(str(x) for x in v1_arch["readers"])
    taps = ",".join(str(x) for x in v1_arch["taps"])

    parts = _header(
        W,
        H,
        f"kora-v1-arch-title-{theme}",
        f"kora-v1-arch-desc-{theme}",
        "Kora v1 Architecture (Kora-150M)",
        V1_ARCH_DESC,
        c,
    )

    cx = 500

    # Top Output Pill
    _pill(
        parts,
        c,
        cx - 186,
        32,
        372,
        44,
        "DualCopyDoc + Joint MTP + softmax",
        rx=13,
        fs=13,
        sub="Tied LM head · ConfidenceGuard",
    )
    parts.append(f'<line x1="{cx}" y1="134" x2="{cx}" y2="81" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')

    # Stacked ×16 Dense SwiGLU Frame
    bx, by, bw, bh = cx - 190, 134, 380, 292
    _stacked_frame(parts, c, bx, by, bw, bh, f"×{layers}")

    # Inside ×16 Dense SwiGLU (Top -> Bottom)
    _pill(parts, c, cx - 158, 150, 148, 30, "SharedSemBank", stroke=c["green"], fill=c["green_fill"], rx=9, fs=12)
    _pill(parts, c, cx + 10, 150, 148, 30, "DepthRoute", stroke=c["stroke_mid"], rx=9, fs=12)
    parts.append(f'<path d="M {cx - 84} 150 L {cx - 84} 141 L {cx} 141" fill="none" stroke="{c["arrow"]}" stroke-width="1.2"/>')
    parts.append(f'<path d="M {cx + 84} 150 L {cx + 84} 141 L {cx} 141" fill="none" stroke="{c["arrow"]}" stroke-width="1.2"/>')

    parts.append(f'<line x1="{cx}" y1="198" x2="{cx}" y2="189" stroke="{c["arrow"]}" stroke-width="1.25"/>')
    parts.append(f'<path d="M {cx} 189 L {cx - 84} 189 L {cx - 84} 184" fill="none" stroke="{c["arrow"]}" stroke-width="1.2" marker-end="url(#arr)"/>')
    parts.append(f'<path d="M {cx} 189 L {cx + 84} 189 L {cx + 84} 184" fill="none" stroke="{c["arrow"]}" stroke-width="1.2" marker-end="url(#arr)"/>')

    _pill(parts, c, cx - 158, 198, 316, 30, "Add & RMSNorm", stroke=c["stroke_mid"], rx=9, fs=12.5)
    parts.append(f'<line x1="{cx}" y1="246" x2="{cx}" y2="232" stroke="{c["arrow"]}" stroke-width="1.35" marker-end="url(#arr)"/>')

    _pill(parts, c, cx - 158, 246, 316, 46, "SwiGLU FFN", rx=11, fs=13, sub=f"d={d_model} · ff={ff:,} · dense")
    parts.append(f'<line x1="{cx}" y1="310" x2="{cx}" y2="296" stroke="{c["arrow"]}" stroke-width="1.35" marker-end="url(#arr)"/>')

    _pill(parts, c, cx - 158, 310, 316, 30, "Add & RMSNorm", stroke=c["stroke_mid"], rx=9, fs=12.5)
    parts.append(f'<line x1="{cx}" y1="358" x2="{cx}" y2="344" stroke="{c["arrow"]}" stroke-width="1.35" marker-end="url(#arr)"/>')

    _pill(
        parts,
        c,
        cx - 158,
        358,
        316,
        44,
        "GQA Attention",
        rx=11,
        fs=13,
        sub=f"GQA {qh}/{kvh} · Full RoPE θ={theta_k}K",
    )

    # Single-stream residual skip lines on right inside ×16
    rx_skip = cx + 172
    parts.append(
        f'<path d="M {cx} 414 L {rx_skip} 414 L {rx_skip} 325 L {cx + 163} 325" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 302 L {rx_skip} 302 L {rx_skip} 213 L {cx + 163} 213" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )

    # Embedding + Static Engram
    parts.append(f'<line x1="{cx}" y1="458" x2="{cx}" y2="431" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')
    _pill(
        parts,
        c,
        cx - 188,
        458,
        376,
        48,
        "Embedding + Static Engram",
        rx=12,
        fs=13.5,
        sub=f"L{s0} & L{s1} · 1-stream residual",
    )

    # Concrete tokens at bottom
    toks = [("def", "plain", 66), ("_sum", "amber", 76), ("(a, b):", "plain", 92), ("...", "plain", 56)]
    tgeom = _render_tokens(parts, c, cx, 546, toks, 511)

    # Left & Right Dot-Leaders
    _leader(parts, c, cx - 186, 54, 266, 46, "4,946 tok/s Q4 Vulkan", c["text"], sub="519 synthetic Q4 CPU", align="end")
    _leader(parts, c, bx, 165, 266, 165, "Memory bus", c["green"], sub=f"L{readers} · Depth L{taps}", align="end")
    _leader(parts, c, bx, 269, 266, 269, "Shipped Kora-150M", c["text"], sub=f"{total_m:.1f}M params · {kv_mib:.1f} MiB KV", align="end")
    _leader(parts, c, cx - 188, 482, 266, 478, "Bigram hash table", c["text"], sub=f"{bi_rows:,} × {bi_dim} bigram", align="end")

    _leader(parts, c, cx + 186, 54, 742, 46, "Joint MTP (k = 1)", c["amber"], sub="RLVR HumanEval 92.3% · MBPP 93.8%", align="start")
    _leader(parts, c, bx + bw + 20, 269, 742, 269, f"{layers}L dense decoder", c["text"], sub=f"{ctx:,} ctx · {flops_m:.1f}M FLOPs/tok", align="start")
    _leader(parts, c, cx + 188, 482, 742, 478, "Trigram hash table", c["text"], sub=f"{tri_rows:,} × {tri_dim} trigram", align="start")

    # Bottom token leader
    _leader(
        parts,
        c,
        tgeom[1][0],
        584,
        tgeom[1][0] + 84,
        632,
        f"hashed at L{s0} & L{s1}",
        c["amber"],
        sub=f"{vocab:,} vocab · byte-level BPE",
        align="start",
    )

    parts.append("</svg>")
    return "\n".join(parts)


def build_block_anatomy(theme: str, svg_cls=None) -> str:
    """Build minimalist side-by-side Standard Transformer (×N) vs Kora Sparse MoE (×N) diagram."""
    c = THEMES[theme]
    W, H = 1040, 640
    parts = _header(
        W,
        H,
        f"kora-block-anatomy-title-{theme}",
        f"kora-block-anatomy-desc-{theme}",
        "Standard Transformer vs Kora Sparse MoE",
        BLOCK_ANATOMY_DESC,
        c,
    )

    lx, vx, rx = 312, 494, 680

    # Column Titles
    parts.append(
        f'<text x="{lx}" y="27" text-anchor="middle" font-family="{MONO}" '
        f'font-size="14.5" font-weight="600" fill="{c["muted"]}">Standard Transformer</text>'
    )
    parts.append(
        f'<text x="{rx}" y="27" text-anchor="middle" font-family="{MONO}" '
        f'font-size="14.5" font-weight="600" fill="{c["text"]}">Kora Sparse MoE</text>'
    )

    # Centered "vs" Divider
    parts.append(
        f'<line x1="{vx}" y1="48" x2="{vx}" y2="286" stroke="{c["stroke_back1"]}" stroke-width="1.2" stroke-dasharray="4 4"/>'
    )
    parts.append(
        f'<text x="{vx}" y="309" text-anchor="middle" font-family="{MONO}" '
        f'font-size="13.5" font-weight="500" fill="{c["muted"]}">vs</text>'
    )
    parts.append(
        f'<line x1="{vx}" y1="324" x2="{vx}" y2="574" stroke="{c["stroke_back1"]}" stroke-width="1.2" stroke-dasharray="4 4"/>'
    )

    # ---- Left Column: Standard Transformer ×N (calm monochrome) ----
    _pill(parts, c, lx - 112, 44, 224, 40, "Linear + softmax", stroke=c["stroke_mid"], rx=12, fs=13)
    parts.append(f'<line x1="{lx}" y1="122" x2="{lx}" y2="89" stroke="{c["arrow"]}" stroke-width="1.35" marker-end="url(#arr)"/>')

    lbx, lby, lbw, lbh = lx - 112, 122, 224, 318
    _stacked_frame(parts, c, lbx, lby, lbw, lbh, "×N")

    # Standard Transformer internal pills (centered slightly left to give right residual lane)
    lcx = lx - 8
    _pill(parts, c, lcx - 88, 158, 176, 34, "Add & norm", stroke=c["stroke_mid"], rx=10, fs=12.5)
    parts.append(f'<line x1="{lcx}" y1="214" x2="{lcx}" y2="196" stroke="{c["arrow"]}" stroke-width="1.3" marker-end="url(#arr)"/>')
    _pill(parts, c, lcx - 88, 214, 176, 42, "Feed-forward", stroke=c["stroke_mid"], rx=10, fs=12.5)
    parts.append(f'<line x1="{lcx}" y1="278" x2="{lcx}" y2="260" stroke="{c["arrow"]}" stroke-width="1.3" marker-end="url(#arr)"/>')
    _pill(parts, c, lcx - 88, 278, 176, 34, "Add & norm", stroke=c["stroke_mid"], rx=10, fs=12.5)
    parts.append(f'<line x1="{lcx}" y1="334" x2="{lcx}" y2="316" stroke="{c["arrow"]}" stroke-width="1.3" marker-end="url(#arr)"/>')
    _pill(parts, c, lcx - 88, 334, 176, 44, "Multi-head attention", stroke=c["stroke"], rx=10, fs=12)
    parts.append(f'<line x1="{lcx}" y1="468" x2="{lcx}" y2="383" stroke="{c["arrow"]}" stroke-width="1.35" marker-end="url(#arr)"/>')

    # Single-stream residual skips
    lskip = lbx + lbw - 15
    parts.append(
        f'<path d="M {lcx} 410 L {lskip} 410 L {lskip} 295 L {lcx + 93} 295" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.2" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {lcx} 268 L {lskip} 268 L {lskip} 175 L {lcx + 93} 175" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.2" marker-end="url(#arr)"/>'
    )

    _pill(parts, c, lx - 112, 468, 224, 38, "Embedding", stroke=c["stroke_mid"], rx=11, fs=13)
    _render_tokens(parts, c, lx, 544, [("The", "plain", 56), ("_cat", "plain", 68), ("_sat", "plain", 68)], 511, gap=8)

    # ---- Right Column: Kora Sparse MoE ×N (monochrome + warm amber focus) ----
    _pill(parts, c, rx - 152, 44, 304, 40, "Linear + DualCopyDoc + softmax", rx=12, fs=13)
    parts.append(f'<line x1="{rx}" y1="122" x2="{rx}" y2="89" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')

    rbx, rby, rbw, rbh = rx - 152, 122, 304, 318
    _stacked_frame(parts, c, rbx, rby, rbw, rbh, "×N")

    rcx = rx - 8
    _pill(parts, c, rcx - 122, 138, 244, 28, "SemBank · DepthRoute", stroke=c["stroke_mid"], rx=9, fs=11.5)
    parts.append(f'<line x1="{rcx}" y1="184" x2="{rcx}" y2="170" stroke="{c["arrow"]}" stroke-width="1.3" marker-end="url(#arr)"/>')
    _pill(parts, c, rcx - 122, 184, 244, 30, "mHC2 mix & norm", stroke=c["stroke_mid"], rx=9, fs=12.5)

    # Parallel Shared FFN + Top-2 MoE (amber focus!)
    _pill(parts, c, rcx - 122, 234, 118, 46, "Shared FFN", rx=10, fs=12, sub="ReLU²")
    _pill(parts, c, rcx + 4, 234, 118, 46, "Top-2 MoE", stroke=c["amber"], fill=c["amber_fill"], rx=10, fs=12, sub="2 of 24")

    parts.append(f'<line x1="{rcx}" y1="300" x2="{rcx}" y2="289" stroke="{c["arrow"]}" stroke-width="1.25"/>')
    parts.append(f'<path d="M {rcx} 289 L {rcx - 63} 289 L {rcx - 63} 285" fill="none" stroke="{c["arrow"]}" stroke-width="1.2" marker-end="url(#arr)"/>')
    parts.append(f'<path d="M {rcx} 289 L {rcx + 63} 289 L {rcx + 63} 285" fill="none" stroke="{c["amber"]}" stroke-width="1.2" marker-end="url(#arr-amber)"/>')
    parts.append(f'<path d="M {rcx - 63} 234 L {rcx - 63} 225 L {rcx} 225 L {rcx} 219" fill="none" stroke="{c["arrow"]}" stroke-width="1.2" marker-end="url(#arr)"/>')
    parts.append(f'<path d="M {rcx + 63} 234 L {rcx + 63} 225 L {rcx} 225" fill="none" stroke="{c["amber"]}" stroke-width="1.2"/>')

    _pill(parts, c, rcx - 122, 300, 244, 30, "mHC2 mix & norm", stroke=c["stroke_mid"], rx=9, fs=12.5)
    parts.append(f'<line x1="{rcx}" y1="350" x2="{rcx}" y2="334" stroke="{c["arrow"]}" stroke-width="1.3" marker-end="url(#arr)"/>')
    _pill(parts, c, rcx - 122, 350, 244, 42, "CanonConv -> GQA + V0", stroke=c["stroke"], rx=10, fs=12.5)
    parts.append(f'<line x1="{rcx}" y1="468" x2="{rcx}" y2="397" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')

    # 2-stream mHC2 bypass lines
    rs1, rs2 = rcx + 136, rcx + 144
    parts.append(
        f'<path d="M {rcx} 418 L {rs1} 418 L {rs1} 317 L {rcx + 127} 317" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.2" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {rcx} 424 L {rs2} 424 L {rs2} 311 L {rcx + 127} 311" '
        f'fill="none" stroke="{c["blue"]}" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )
    parts.append(
        f'<path d="M {rcx} 292 L {rs1} 292 L {rs1} 201 L {rcx + 127} 201" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.2" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {rcx} 297 L {rs2} 297 L {rs2} 195 L {rcx + 127} 195" '
        f'fill="none" stroke="{c["blue"]}" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )

    _pill(parts, c, rx - 138, 468, 276, 38, "Embedding + Engram", stroke=c["stroke"], rx=11, fs=13)
    _render_tokens(parts, c, rx, 544, [("The", "plain", 56), ("_cat", "amber", 68), ("_sat", "plain", 68)], 511, gap=8)

    # 3 Clean Margin Callouts
    _leader(parts, c, lbx, 286, 166, 286, "1-stream dense", c["text"], sub="dense residual", align="end", fs=14)
    _leader(parts, c, rbx + rbw + 20, 257, 874, 250, "Sparse compute", c["amber"], sub="Shared + Top-2 MoE", align="start", fs=14)
    _leader(parts, c, rbx + rbw + 20, 371, 874, 364, "2-stream mHC2", c["blue"], sub="CanonConv + V0", align="start", fs=14)

    parts.append("</svg>")
    return "\n".join(parts)


def build_v25_architecture(theme: str, svg_cls=None) -> str:
    """Build minimalist Cartesia-style Kora v2.5 (Wave 9 milestone) architecture diagram."""
    c = THEMES[theme]
    W, H = 1040, 660
    parts = _header(
        W,
        H,
        f"kora-v25-arch-title-{theme}",
        f"kora-v25-arch-desc-{theme}",
        "Kora v2.5 Architecture (Wave 9)",
        V25_ARCH_DESC,
        c,
    )

    cx = 510

    # Top Output Pill
    _pill(
        parts,
        c,
        cx - 184,
        30,
        368,
        44,
        "Linear + DualCopyDoc N4 + softmax",
        rx=13,
        fs=13,
        sub="(1 - λ) P_vocab + λ P_dual",
    )
    parts.append(f'<line x1="{cx}" y1="94" x2="{cx}" y2="79" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')

    # DepthBackout G3 Pill
    _pill(
        parts,
        c,
        cx - 184,
        94,
        368,
        44,
        "DepthBackout G3",
        rx=12,
        fs=13.5,
        sub="3 tap weights + 1 stream-mix scalar",
    )
    parts.append(f'<line x1="{cx}" y1="168" x2="{cx}" y2="143" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')

    # Stacked ×12 Sparse MoE Frame
    bx, by, bw, bh = cx - 190, 168, 380, 194
    _stacked_frame(parts, c, bx, by, bw, bh, "×12")
    parts.append(
        f'<text x="{bx + 18}" y="{by + 25}" text-anchor="start" font-family="{MONO}" '
        f'font-size="12.5" font-weight="600" fill="{c["text"]}">Sparse MoE · L2–L13</text>'
    )
    parts.append(
        f'<text x="{bx + bw - 18}" y="{by + 25}" text-anchor="end" font-family="{MONO}" '
        f'font-size="11" fill="{c["muted"]}">14L · 4K · Wave 9</text>'
    )

    _pill(parts, c, cx - 162, 222, 152, 48, "Shared FFN", rx=11, fs=13, sub="ReLU² · 1,440")
    _pill(
        parts,
        c,
        cx + 8,
        222,
        154,
        48,
        "Top-2 MoE",
        stroke=c["amber"],
        fill=c["amber_fill"],
        rx=11,
        fs=13,
        sub="2 of 24 · ReLU²",
    )

    parts.append(f'<line x1="{cx}" y1="296" x2="{cx}" y2="282" stroke="{c["arrow"]}" stroke-width="1.3"/>')
    parts.append(
        f'<path d="M {cx} 282 L {cx - 86} 282 L {cx - 86} 275" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 282 L {cx + 85} 282 L {cx + 85} 275" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.25" marker-end="url(#arr-amber)"/>'
    )
    parts.append(
        f'<path d="M {cx - 86} 222 L {cx - 86} 210 L {cx} 210 L {cx} 174" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(f'<path d="M {cx + 85} 222 L {cx + 85} 210 L {cx} 210" fill="none" stroke="{c["amber"]}" stroke-width="1.25"/>')

    _pill(
        parts,
        c,
        cx - 162,
        296,
        324,
        46,
        "10× CanonConv -> GQA + mHC2",
        rx=11,
        fs=12.5,
        sub="QK-Norm · 50% Partial RoPE",
    )

    # L0-L1 Dense Prelude & Embedding + SkipHashEngram N2
    parts.append(f'<line x1="{cx}" y1="392" x2="{cx}" y2="367" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')
    _pill(
        parts,
        c,
        cx - 184,
        392,
        368,
        44,
        "L0–L1 Dense Prelude",
        rx=12,
        fs=13.5,
        sub="2× ReLU² (d_ff 3,168) · L0 tap",
    )
    parts.append(f'<line x1="{cx}" y1="464" x2="{cx}" y2="441" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')
    _pill(
        parts,
        c,
        cx - 194,
        464,
        388,
        44,
        "Embedding + SkipHashEngram N2",
        rx=12,
        fs=12.5,
        sub="8 tables · L1 & L10 · 49.9× fewer collisions",
    )

    # Concrete tokens at bottom
    toks = [("def", "plain", 66), ("_v25", "amber", 76), ("(x):", "plain", 76), ("...", "plain", 56)]
    tgeom = _render_tokens(parts, c, cx, 540, toks, 513)

    # Left & Right Dot-Leaders
    _leader(parts, c, cx - 184, 52, 272, 42, "DualCopyDoc + Flash", c["amber"], sub="7.93× FlashDualCopyDoc", align="end")
    _leader(parts, c, bx, 204, 272, 198, "SharedSemBank XOR", c["green"], sub="L3·L7·L10 · 4×128³", align="end")
    _leader(parts, c, bx, 319, 272, 319, "10× CanonConv LR", c["text"], sub="≈48× lag energy (reported)", align="end")
    _leader(parts, c, cx - 194, 486, 272, 482, "NorMuon on memory", c["text"], sub="11 matrices + Sinkhorn 0.98", align="end")

    _leader(parts, c, cx + 184, 52, 754, 42, "2×32 pointer heads", c["text"], sub="B16 4K · 20.84× VRAM", align="start")
    _leader(parts, c, cx + 184, 116, 754, 114, "DepthRoute (L0..L12)", c["text"], sub="5 RMS taps · read-only", align="start")
    _leader(parts, c, bx + bw + 20, 246, 754, 246, "Wave 9 G4 validation", c["text"], sub="0.99129 BPB · −10.43% vs T0", align="start")
    _leader(parts, c, cx + 194, 486, 754, 482, "SkipHashEngram N2", c["text"], sub="3 bi · 3 tri · 2 skip heads", align="start")

    # Bottom token callout
    _leader(
        parts,
        c,
        tgeom[1][0],
        578,
        tgeom[1][0] + 92,
        618,
        "hashed as 2..3-grams",
        c["amber"],
        sub="Cooldown RegAnneal · −0.0033 Mix",
        align="start",
    )

    parts.append("</svg>")
    return "\n".join(parts)


_DEFAULT_ARCH = {
    "layers": 14,
    "d": 768,
    "q_heads": 12,
    "kv_heads": 4,
    "vocab": 32768,
    "dense_ff": 3168,
    "shared_ff": 1440,
    "routed_ff": 864,
    "experts": 24,
    "top_k": 2,
    "engram": ((262_144, 64, 1), (131_072, 64, 10)),
    "readers": (3, 7, 10),
    "taps": (0, 3, 6, 9, 12),
    "q8_mib": 484.7,
    "flash_params": 6_892_188,
    "draft": (2, 8),
}

FROZEN_V2_ARCH_DESC = (
    "Minimalist monograph schematic of the Frozen Kora v2 architecture (502M stored, 152M active, 14 layers). "
    "Concrete bottom tokens feed Embedding plus Static Engram (262K x 64 at L1 and 131K x 64 at L10) and "
    "L0-L1 Dense Prelude (d_ff 3,168) into a stacked x12 Sparse MoE core (L2-L13, Shared ReLU-squared FFN "
    "d_ff 1,440 plus Top-2 of 24 routed experts d_ff 864 via F.grouped_mm, CanonConv to GQA 12/4 with 50% "
    "Partial RoPE and mHC2) with SharedSemBank (Latin-Square XOR at L3, L7, L10) and DepthRoute (stride-3 "
    "checkpoints L0..L12), exiting into Linear plus CopyDoc, Witness and detached ConfidenceGuard, with a "
    "dashed 6.89M KoraFlash sidecar drafting 2-8 tokens after pretraining."
)


def build_architecture(theme: str, arch: dict | None = None, svg_cls=None) -> str:
    """Build minimalist Cartesia-style Frozen Kora v2 (502M / 152M active) architecture diagram."""
    c = THEMES[theme]
    a = arch if arch is not None else _DEFAULT_ARCH
    W, H = 1040, 660
    parts = _header(
        W,
        H,
        f"kora-arch-title-{theme}",
        f"kora-arch-desc-{theme}",
        "Frozen Kora v2 Architecture",
        FROZEN_V2_ARCH_DESC,
        c,
    )

    cx = 470
    (e1_rows, e1_dim, e1_at), (e2_rows, e2_dim, e2_at) = a["engram"]
    readers_str = "·".join(f"L{k}" for k in a["readers"])
    taps = a["taps"]
    taps_str = f"L{taps[0]}..L{taps[-1]}"
    lo, hi = a["draft"]

    # Top Output Pill
    _pill(
        parts,
        c,
        cx - 178,
        34,
        356,
        44,
        "Linear + CopyDoc + softmax",
        rx=13,
        fs=13.5,
        sub="(1 - λ) P_LM + λ P_copy · Witness",
    )
    parts.append(f'<line x1="{cx}" y1="116" x2="{cx}" y2="83" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')

    # Stacked ×12 Sparse MoE Frame
    bx, by, bw, bh = cx - 190, 116, 380, 212
    _stacked_frame(parts, c, bx, by, bw, bh, f"×{a['layers'] - 2}")
    parts.append(
        f'<text x="{bx + 18}" y="{by + 25}" text-anchor="start" font-family="{MONO}" '
        f'font-size="12.5" font-weight="600" fill="{c["text"]}">Sparse MoE · L2–L{a["layers"] - 1}</text>'
    )
    parts.append(
        f'<text x="{bx + bw - 18}" y="{by + 25}" text-anchor="end" font-family="{MONO}" '
        f'font-size="11" fill="{c["muted"]}">{a["layers"]}L · d={a["d"]} · {a["q8_mib"]:.0f} MiB Q8</text>'
    )

    _pill(parts, c, cx - 162, 174, 152, 48, "Shared FFN", rx=11, fs=13, sub=f"ReLU² · {a['shared_ff']:,}")
    _pill(
        parts,
        c,
        cx + 8,
        174,
        154,
        48,
        f"Top-{a['top_k']} MoE",
        stroke=c["amber"],
        fill=c["amber_fill"],
        rx=11,
        fs=13,
        sub=f"{a['top_k']} of {a['experts']} · d_ff {a['routed_ff']}",
    )

    parts.append(f'<line x1="{cx}" y1="252" x2="{cx}" y2="238" stroke="{c["arrow"]}" stroke-width="1.3"/>')
    parts.append(
        f'<path d="M {cx} 238 L {cx - 86} 238 L {cx - 86} 227" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(
        f'<path d="M {cx} 238 L {cx + 85} 238 L {cx + 85} 227" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.25" marker-end="url(#arr-amber)"/>'
    )
    parts.append(
        f'<path d="M {cx - 86} 174 L {cx - 86} 160 L {cx} 160 L {cx} 122" '
        f'fill="none" stroke="{c["arrow"]}" stroke-width="1.25" marker-end="url(#arr)"/>'
    )
    parts.append(f'<path d="M {cx + 85} 174 L {cx + 85} 160 L {cx} 160" fill="none" stroke="{c["amber"]}" stroke-width="1.25"/>')

    _pill(
        parts,
        c,
        cx - 162,
        252,
        324,
        48,
        f"CanonConv -> GQA {a['q_heads']}/{a['kv_heads']} + mHC2",
        rx=11,
        fs=12.5,
        sub="50% Partial RoPE · F.grouped_mm",
    )

    # L0-L1 Dense Prelude
    parts.append(f'<line x1="{cx}" y1="364" x2="{cx}" y2="333" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')
    _pill(
        parts,
        c,
        cx - 178,
        364,
        356,
        46,
        "L0–L1 Dense Prelude",
        rx=12,
        fs=13.5,
        sub=f"2× ReLU² · d_ff {a['dense_ff']:,} · 2-stream seed",
    )

    # Embedding + Static Engram
    parts.append(f'<line x1="{cx}" y1="442" x2="{cx}" y2="415" stroke="{c["arrow"]}" stroke-width="1.4" marker-end="url(#arr)"/>')
    _pill(
        parts,
        c,
        cx - 188,
        442,
        376,
        46,
        "Embedding + Static Engram",
        rx=12,
        fs=13,
        sub=f"V={a['vocab']:,} · {e1_rows // 1000}K@L{e1_at} & {e2_rows // 1000}K@L{e2_at}",
    )

    # Bottom concrete tokens
    toks = [("def", "plain", 66), ("_kora", "amber", 82), ("(x):", "plain", 76), ("...", "plain", 56)]
    tgeom = _render_tokens(parts, c, cx, 524, toks, 493)

    # Dashed KoraFlash Sidecar on the right
    fx, fy, fw, fh = 738, 304, 248, 86
    parts.append(
        f'<rect x="{fx}" y="{fy}" width="{fw}" height="{fh}" rx="14" '
        f'fill="{c["card"]}" stroke="{c["blue"]}" stroke-width="1.35" stroke-dasharray="6 4"/>'
    )
    parts.append(
        f'<text x="{fx + fw / 2:.1f}" y="{fy + 26}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="13.5" font-weight="600" fill="{c["blue"]}">KoraFlash sidecar</text>'
    )
    parts.append(
        f'<text x="{fx + fw / 2:.1f}" y="{fy + 46}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11.2" fill="{c["text"]}">{a["flash_params"] / 1e6:.2f}M · drafts {lo}–{hi} tokens</text>'
    )
    parts.append(
        f'<text x="{fx + fw / 2:.1f}" y="{fy + 66}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11" fill="{c["muted"]}">read-only taps · exact rollback</text>'
    )
    parts.append(
        f'<path d="M {bx + bw + 20} 288 L 704 288 L 704 347 L {fx - 6} 347" '
        f'fill="none" stroke="{c["blue"]}" stroke-width="1.25" stroke-dasharray="4 3" marker-end="url(#arr-blue)"/>'
    )

    # Left & Right Dot-Leaders
    _leader(parts, c, cx - 178, 56, 248, 48, "ConfidenceGuard", c["amber"], sub="detached pointer gate", align="end")
    _leader(parts, c, bx, 174, 248, 166, "SharedSemBank XOR", c["green"], sub=f"{readers_str} · 4×128³", align="end")
    _leader(parts, c, bx, 276, 248, 276, "Loss-free MoE balance", c["text"], sub="EMA bias · 0 aux loss", align="end")
    _leader(parts, c, cx - 188, 465, 248, 462, "Static n-gram tables", c["text"], sub=f"{e1_rows // 1000}K×{e1_dim} · {e2_rows // 1000}K×{e2_dim}", align="end")

    _leader(parts, c, cx + 178, 56, 738, 48, "502M / 152M active", c["text"], sub="Global 4K · 3:1 SWA-1024", align="start")
    _leader(parts, c, bx + bw + 20, 174, 738, 166, f"DepthRoute ({taps_str})", c["text"], sub=f"{len(taps)} RMS taps · stride 3", align="start")
    _leader(parts, c, cx + 188, 465, 738, 462, "Frozen v2 design", c["text"], sub="NorMuon + Sinkhorn", align="start")

    # Bottom token callout
    _leader(
        parts,
        c,
        tgeom[1][0],
        562,
        tgeom[1][0] + 92,
        604,
        "hashed as 2..3-grams",
        c["amber"],
        sub="exact suffix hints -> KoraFlash",
        align="start",
    )

    parts.append("</svg>")
    return "\n".join(parts)


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent
    for name, fn in (
        ("kora_architecture", build_architecture),
        ("kora_v27_architecture", build_v27_architecture),
        ("kora_v1_architecture", build_v1_architecture),
        ("kora_block_anatomy", build_block_anatomy),
        ("kora_v25_architecture", build_v25_architecture),
    ):
        for t in ("light", "dark"):
            (out_dir / f"{name}_{t}.svg").write_text(fn(t), encoding="utf-8", newline="\n")
    print("Wrote 8 legacy minimalist SVGs.")
