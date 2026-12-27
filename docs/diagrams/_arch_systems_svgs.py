"""Minimalist Cartesia/monograph-style systems SVGs for Kora v3.0-E dynamics & Rust/KoraFlash decoder.

Exports:
    build_v30_training_dynamics(theme, svg_cls=None) -> str
    build_kora_rs_decoder_speculative(theme, svg_cls=None) -> str
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from _arch_core_svgs import _arch_caption, _arch_legend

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

TRAINING_DYNAMICS_DESC = (
    "Minimalist monograph systems diagram showing how Kora v3.0-E improves quality at zero inference cost. "
    "On the left, four interacting training-time controllers — Adaptive Semantic Regularizer (22.4 to 63.8/64 keys), "
    "4-Bucket ZClip plus Pointer Head-Muon (L9 gate 3.4x), Hash-Collision Guard plus BOS-Safe Vocab (~10x lower hash norm), "
    "and Per-Head Q/KV Orthogonalization plus mHC2 ceiling guard and Scale-Safe Tri-SWA (L10 saturation 100% to 0%) — "
    "form a super-additive training loop (-0.00344 BPB synergy, 0.0000 erosion, 2.97x tighter seed spread). "
    "Across the dashed export boundary, all four controllers are discarded, leaving an identical KORA2 inference binary "
    "(+0 parameters, +0 FLOPs/token, +0 B KV cache) delivering 4,248 tok/s AVX-512 Q4_0 CPU decode with 64/64 parity "
    "and two-seed verified gains of -0.00352 BPB Mix, -0.0081 OOD Wiki, and +0.65 pp LAMBADA."
)

RUST_SPECULATIVE_DESC = (
    "Minimalist monograph decoder diagram of kora-rs-v27 and KoraFlash lossless speculative decoding on a concrete "
    "token sequence (The _cat _sat _on plus draft token _the). Target token _on and one KoraFlash draft token _the "
    "(proposed from 5 pre-route RMS anchors) enter the stacked 14-layer kora-rs-v27 CPU decoder (KORA2 mmap with "
    "SHA-256 and 16-channel AVX-512 Q4_0, zero heap allocations, fused Shared plus Top-2 MoE at 4,248 tok/s B1 "
    "and 5,482 tok/s B16) in one parallel masked 2-slot pass using a 4th temporary Canon lag slot to protect the "
    "3 committed lags. At the top, Accept commits KV, Canon and Witness to emit 2 exact tokens in 1 pass; Reject "
    "discards the 4th temporary slot for 100% lossless distribution and seed parity."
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


def build_v30_training_dynamics(theme: str, svg_cls=None) -> str:
    """Build minimalist Cartesia-style Kora v3.0-E zero-inference-cost training loop diagram."""
    c = THEMES[theme]
    W, H = 1040, 672
    parts = _header(
        W,
        H,
        f"kora-v30-dynamics-title-{theme}",
        f"kora-v30-dynamics-desc-{theme}",
        "How Kora v3.0-E trains at zero inference cost",
        TRAINING_DYNAMICS_DESC,
        c,
    )

    _arch_caption(parts, c, "Kora v3.0-E · Training dynamics and KORA2 export")

    # Top minimalist zone captions
    parts.append(
        f'<text x="58" y="54" font-family="{MONO}" font-size="13" font-weight="500" '
        f'fill="{c["muted"]}">TRAINING ONLY · 4 INTERACTING CONTROLLERS</text>'
    )
    parts.append(
        f'<text x="720" y="54" font-family="{MONO}" font-size="13" font-weight="500" '
        f'fill="{c["green"]}">INFERENCE · ZERO OVERHEAD</text>'
    )

    # --- Left Column: 4 Calm Neutral-First Controller Pills ---
    px, pw, ph = 58, 286, 62
    controllers = [
        (104, "Adaptive SemReg", "keys 22.4 -> 63.8/64 · 64 peak", c["muted"], c["pill"], "arr"),
        (194, "4-Bucket ZClip + HeadMuon", "decoupled clip · L9 gate 3.4×", c["muted"], c["pill"], "arr"),
        (284, "HashGuard + BOS-Safe", "SNR decay · zero BOS drift", c["muted"], c["pill"], "arr"),
        (374, "HeadKV + Cap + Tri-SWA", "L10 cap 100% -> 0% · 0 erosion", c["amber"], c["amber_fill"], "arr-amber"),
    ]

    # Center Stacked Kora Model Card (in training zone)
    mx, my, mw, mh = 414, 178, 214, 198
    parts.append(
        f'<rect x="{mx + 16}" y="{my - 12}" width="{mw}" height="{mh}" rx="18" '
        f'fill="{c["card_back2"]}" stroke="{c["stroke_back2"]}" stroke-width="1.2"/>'
    )
    parts.append(
        f'<rect x="{mx + 8}" y="{my - 6}" width="{mw}" height="{mh}" rx="18" '
        f'fill="{c["card_back1"]}" stroke="{c["stroke_back1"]}" stroke-width="1.25"/>'
    )
    parts.append(
        f'<rect x="{mx}" y="{my}" width="{mw}" height="{mh}" rx="18" '
        f'fill="{c["card"]}" stroke="{c["stroke"]}" stroke-width="1.4"/>'
    )
    parts.append(
        f'<text x="{mx + mw/2:.1f}" y="{my + 72}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="15.5" font-weight="600" fill="{c["text"]}">Kora Sparse MoE</text>'
    )
    parts.append(
        f'<text x="{mx + mw/2:.1f}" y="{my + 96}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="12" fill="{c["muted"]}">510M / 160M active</text>'
    )
    parts.append(
        f'<text x="{mx + mw/2:.1f}" y="{my + 116}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="12" fill="{c["muted"]}">103M / 56M arena</text>'
    )
    _pill(parts, c, mx + 24, my + 136, mw - 48, 36, "−0.00344 synergy", stroke=c["green"], fill=c["green_fill"], rx=9, fs=12)

    # Draw 4 pills + crisp orthogonal connectors into model card
    bus_x = 376
    for y, title, sub, col, fl, arr_id in controllers:
        _pill(parts, c, px, y, pw, ph, title, stroke=col, fill=fl, rx=12, fs=13.5, sub=sub)
        cy = y + ph / 2
        target_y = my + 38 + (y - 104) * (122 / 270)
        parts.append(
            f'<path d="M {px + pw} {cy:.1f} L {bus_x} {cy:.1f} L {bus_x} {target_y:.1f} L {mx - 6} {target_y:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="1.35" marker-end="url(#{arr_id})"/>'
        )

    # Bottom synergy callout under training loop
    _leader(
        parts,
        c,
        mx + mw / 2,
        my + mh,
        mx + mw / 2 - 42,
        496,
        "2.97× tighter seed spread",
        c["blue"],
        sub="0.0000 erosion across seeds 4829 & 9059",
        align="end",
    )

    # --- Crisp Vertical Dashed Export Boundary ---
    ex = 678
    parts.append(
        f'<line x1="{ex}" y1="78" x2="{ex}" y2="578" '
        f'stroke="{c["stroke_mid"]}" stroke-width="1.3" stroke-dasharray="6 5"/>'
    )
    # Clean arrow crossing export boundary
    parts.append(
        f'<line x1="{mx + mw + 18}" y1="{my + mh/2:.1f}" x2="{720 - 8}" y2="{my + mh/2:.1f}" '
        f'stroke="{c["green"]}" stroke-width="1.6" marker-end="url(#arr-green)"/>'
    )
    parts.append(
        f'<circle cx="{ex}" cy="{my + mh/2:.1f}" r="4.2" fill="{c["green"]}"/>'
    )
    parts.append(
        f'<text x="{ex}" y="604" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11.5" fill="{c["muted"]}">export boundary · controllers dropped</text>'
    )

    # --- Right Zone: Identical KORA2 Inference Binary ---
    ix, iy, iw, ih = 722, 134, 260, 286
    parts.append(
        f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" rx="20" '
        f'fill="{c["card"]}" stroke="{c["green"]}" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{ix + iw/2:.1f}" y="{iy + 40}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="16" font-weight="600" fill="{c["text"]}">KORA2 Binary</text>'
    )
    parts.append(
        f'<text x="{ix + iw/2:.1f}" y="{iy + 61}" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11.5" fill="{c["muted"]}">identical inference graph</text>'
    )

    # Three clean zero-overhead pills inside KORA2 card
    _pill(parts, c, ix + 24, iy + 84, iw - 48, 34, "+0 parameters", stroke=c["stroke_mid"], rx=9, fs=13)
    _pill(parts, c, ix + 24, iy + 130, iw - 48, 34, "+0 FLOPs / token", stroke=c["stroke_mid"], rx=9, fs=13)
    _pill(parts, c, ix + 24, iy + 176, iw - 48, 34, "+0 B KV cache", stroke=c["stroke_mid"], rx=9, fs=13)

    _pill(
        parts,
        c,
        ix + 24,
        iy + 226,
        iw - 48,
        40,
        "4,248 tok/s CPU Q4_0",
        stroke=c["green"],
        fill=c["green_fill"],
        rx=10,
        fs=12.5,
        sub="64/64 exact parity",
    )

    # Bottom right 2-seed proof leader (plenty of right margin!)
    _leader(
        parts,
        c,
        ix + 24,
        iy + ih,
        ix + 24,
        496,
        "−0.00352 BPB Mix",
        c["green"],
        sub="−0.0081 Wiki · +0.65 pp LAMBADA",
        align="start",
    )

    _arch_legend(parts, c, H - 18, (
        ("muted", "Training-only controllers"),
        ("amber", "Ceiling & tail stabilizer"),
        ("blue", "Multi-seed variance reduction"),
        ("green", "Zero-cost export & KORA2 gains"),
    ))
    parts.append("</svg>")
    return "\n".join(parts)


def build_kora_rs_decoder_speculative(theme: str, svg_cls=None) -> str:
    """Build minimalist Cartesia-style kora-rs-v27 CPU decoder & KoraFlash lossless speculation diagram."""
    c = THEMES[theme]
    W, H = 1040, 732
    parts = _header(
        W,
        H,
        f"kora-rs-spec-title-{theme}",
        f"kora-rs-spec-desc-{theme}",
        "kora-rs-v27 native Rust CPU decoder and KoraFlash speculation",
        RUST_SPECULATIVE_DESC,
        c,
    )

    _arch_caption(parts, c, "kora-rs-v27 · Lossless speculative decoding with KoraFlash on CPU")
    cx = 470

    # --- Top Fork: Accept vs Reject Outcome Pills ---
    _pill(
        parts,
        c,
        cx - 235,
        42,
        215,
        48,
        "Accept -> 2 tokens",
        stroke=c["green"],
        fill=c["green_fill"],
        rx=12,
        fs=13.5,
        sub="commit KV + Canon + Copy",
    )
    _pill(
        parts,
        c,
        cx + 20,
        42,
        215,
        48,
        "Reject -> drop [tmp]",
        stroke=c["amber"],
        fill=c["amber_fill"],
        rx=12,
        fs=13.5,
        sub="100% lossless parity",
    )

    # Fork arrows from block top to Accept / Reject
    parts.append(
        f'<path d="M {cx} 142 L {cx} 114 L {cx - 127} 114 L {cx - 127} 96" '
        f'fill="none" stroke="{c["green"]}" stroke-width="1.4" marker-end="url(#arr-green)"/>'
    )
    parts.append(
        f'<path d="M {cx} 142 L {cx} 114 L {cx + 127} 114 L {cx + 127} 96" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.4" marker-end="url(#arr-amber)"/>'
    )

    # --- Stacked ×14 kora-rs-v27 CPU Decoder Frame ---
    bx, by, bw, bh = cx - 215, 142, 430, 326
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

    # Inside kora-rs-v27 block (Bottom -> Top)
    # 1. KORA2 mmap + AVX-512 Q4_0
    _pill(parts, c, cx - 165, 396, 330, 48, "KORA2 mmap · AVX-512 Q4_0", stroke=c["stroke_mid"], rx=11, fs=13.5, sub="SHA-256 · CRC32 · 0 heap allocs")
    parts.append(f'<line x1="{cx}" y1="396" x2="{cx}" y2="372" stroke="{c["arrow"]}" stroke-width="1.35" marker-end="url(#arr)"/>')

    # 2. Dual-mode Sparse MoE
    _pill(parts, c, cx - 165, 316, 330, 50, "Fused Shared + Top-2 MoE", stroke=c["blue"], fill=c["blue_fill"], rx=11, fs=13.5, sub="B1 4,248 tok/s · B16 5,482 tok/s")
    parts.append(f'<line x1="{cx}" y1="316" x2="{cx}" y2="292" stroke="{c["arrow"]}" stroke-width="1.35" marker-end="url(#arr)"/>')

    # 3. Masked 2-Slot Verify Island + 4-Slot Canon Ring (calm neutral frame, amber focus on [tmp])
    parts.append(
        f'<rect x="{cx - 165}" y="168" width="330" height="118" rx="14" '
        f'fill="{c["pill"]}" stroke="{c["stroke"]}" stroke-width="1.35"/>'
    )
    parts.append(
        f'<text x="{cx}" y="194" text-anchor="middle" font-family="{MONO}" '
        f'font-size="13.5" font-weight="600" fill="{c["text"]}">2-slot masked verify pass</text>'
    )
    parts.append(
        f'<text x="{cx}" y="213" text-anchor="middle" font-family="{MONO}" '
        f'font-size="11.5" fill="{c["muted"]}">scores [_on] and [_the] together</text>'
    )

    # Sleek 4-slot Canon ring inside the verify card: [t-3] [t-2] [t-1] [tmp]
    slots = [
        ("t-3", False),
        ("t-2", False),
        ("t-1", False),
        ("tmp", True),
    ]
    sw, sh, sgap = 64, 34, 10
    sx0 = cx - (4 * sw + 3 * sgap) / 2
    sy0 = 232
    for lbl, is_tmp in slots:
        _pill(
            parts,
            c,
            sx0,
            sy0,
            sw,
            sh,
            lbl,
            stroke=c["amber"] if is_tmp else c["stroke_mid"],
            fill=c["amber_fill"] if is_tmp else c["card"],
            txt_color=c["amber"] if is_tmp else c["text"],
            rx=8,
            fs=12.5,
            dash="4 3" if is_tmp else None,
        )
        sx0 += sw + sgap

    # --- Left & Right Minimalist Leader Callouts (neutral-first) ---
    _leader(parts, c, bx, 248, bx - 46, 240, "4-slot Canon ring", c["amber"], sub="4th slot guards lags", align="end")
    _leader(parts, c, bx, 341, bx - 46, 348, "Pure Rust CPU", c["text"], sub="0 Python · 0 GPU", align="end", dot_color=c["blue"])

    _leader(parts, c, bx + bw + 10, 226, bx + bw + 66, 220, "kora-rs-v27", c["text"], sub="1.51 MB · OpenAI SSE", align="start")
    _leader(parts, c, bx + bw, 341, bx + bw + 66, 348, "510M-A160M CPU", c["text"], sub="2,024 tok/s Q4_0 B1", align="start", dot_color=c["blue"])

    # --- KoraFlash Side Draft Pill (proposes [_the] from 5 anchors!) ---
    kx, ky, kw, kh = 766, 488, 212, 54
    _pill(parts, c, kx, ky, kw, kh, "KoraFlash head", stroke=c["amber"], fill=c["amber_fill"], rx=12, fs=13.5, sub="5 anchors · <=256 ctx")
    # Dashed arrow from block anchors to KoraFlash head
    parts.append(
        f'<path d="M {bx + bw} 420 L {kx + kw/2:.1f} 420 L {kx + kw/2:.1f} {ky - 6}" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.3" stroke-dasharray="5 4" marker-end="url(#arr-amber)"/>'
    )

    # --- Concrete Tokens at Bottom ---
    # [The] [_cat] [_sat] [_on] [_the]
    toks = [
        ("The", "plain", 62),
        ("_cat", "plain", 74),
        ("_sat", "plain", 74),
        ("_on", "blue", 68),
        ("_the", "amber_dash", 78),
    ]
    gap = 10
    total_w = sum(w for _, _, w in toks) + gap * (len(toks) - 1)
    tx = cx - total_w / 2
    ty = 562
    centers = {}
    for idx, (tok, kind, tw) in enumerate(toks):
        centers[idx] = tx + tw / 2
        if kind == "blue":
            _pill(parts, c, tx, ty, tw, 42, tok, stroke=c["blue"], fill=c["blue_fill"], rx=10, fs=15)
        elif kind == "amber_dash":
            _pill(parts, c, tx, ty, tw, 42, tok, stroke=c["amber"], fill=c["amber_fill"], rx=10, fs=15, dash="5 3")
        else:
            _pill(parts, c, tx, ty, tw, 42, tok, stroke=c["stroke_mid"], txt_color=c["muted"], rx=10, fs=15)
        tx += tw + gap

    # Parallel 2-slot entry arrows from [_on] and [_the] up into the decoder block
    parts.append(
        f'<line x1="{centers[3]:.1f}" y1="{ty}" x2="{centers[3]:.1f}" y2="{by + bh + 6}" '
        f'stroke="{c["blue"]}" stroke-width="1.45" marker-end="url(#arr-blue)"/>'
    )
    parts.append(
        f'<line x1="{centers[4]:.1f}" y1="{ty}" x2="{centers[4]:.1f}" y2="{by + bh + 6}" '
        f'stroke="{c["amber"]}" stroke-width="1.45" stroke-dasharray="5 3" marker-end="url(#arr-amber)"/>'
    )
    # Arrow from KoraFlash head into draft token [_the] with crisp visible horizontal entry stub
    parts.append(
        f'<path d="M {kx} {ky + kh/2:.1f} L {centers[4] + 58:.1f} {ky + kh/2:.1f} L {centers[4] + 58:.1f} {ty + 21} L {centers[4] + 44:.1f} {ty + 21}" '
        f'fill="none" stroke="{c["amber"]}" stroke-width="1.35" marker-end="url(#arr-amber)"/>'
    )

    # Bottom leader callouts
    _leader(parts, c, centers[3], ty + 42, centers[3] - 90, ty + 84, "target token", c["blue"], align="end")
    _leader(parts, c, centers[4], ty + 42, centers[4] + 78, ty + 84, "1 draft proposal", c["amber"], align="start")

    _arch_legend(parts, c, H - 18, (
        ("stroke", "Zero-alloc CPU trunk"),
        ("blue", "Target token & AVX-512 MoE"),
        ("amber", "Draft token & 4th temp Canon slot"),
        ("green", "Lossless 2-token accept"),
    ))
    parts.append("</svg>")
    return "\n".join(parts)


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent
    for name, fn in (
        ("kora_v30_training_dynamics", build_v30_training_dynamics),
        ("kora_rs_decoder_speculative", build_kora_rs_decoder_speculative),
    ):
        for t in ("light", "dark"):
            (out_dir / f"{name}_{t}.svg").write_text(fn(t), encoding="utf-8", newline="\n")
    print("Wrote 4 systems minimalist SVGs.")
