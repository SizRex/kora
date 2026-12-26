"""Minimalist GitHub-native monograph chart builders for Kora benchmark and curve SVGs.

Exports:
    build_v27_wave11_bridge(theme: str, rd=None) -> str
    build_v25_benchmarks(theme: str, rd=None) -> str
    build_learning_curves(theme: str, rd=None) -> str
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

MONO = "'JetBrains Mono', 'Cascadia Mono', 'SF Mono', Menlo, Consolas, ui-monospace, monospace"


def _resolve_rd(rd):
    """Lazily resolve render_diagrams without top-level circular imports."""
    if rd is not None:
        return rd
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "THEMES") and hasattr(main_mod, "WAVE11_ARMS"):
        return main_mod
    import render_diagrams
    return render_diagrams


def _num(v: float) -> str:
    out = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if out in ("-0", "") else out


def _lin(d0: float, d1: float, r0: float, r1: float):
    k = (r1 - r0) / (d1 - d0)
    return lambda v: r0 + (v - d0) * k


def _panel_stroke(theme: str, c: dict) -> str:
    return "#262C36" if theme == "dark" else c["axis"]


def _svg_open(
    key: str,
    w: int,
    h: int,
    theme: str,
    title: str,
    desc: str,
    c: dict,
    clips: list[str] | None = None,
) -> list[str]:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="{key}-t {key}-d">',
        f'<title id="{key}-t">{escape(title)}</title>',
        f'<desc id="{key}-d">{escape(desc)}</desc>',
        "<defs>",
        f"<style>text{{font-family:{MONO}}}.n{{font-variant-numeric:tabular-nums}}</style>",
    ]
    if clips:
        parts.extend(clips)
    parts.append("</defs>")
    parts.append(f'<rect x="0" y="0" width="{w}" height="{h}" fill="{c["canvas"]}"/>')
    return parts


def _rect(
    parts: list[str],
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    *,
    stroke: str | None = None,
    sw: float = 1.0,
    rx: float = 0.0,
    dash: str | None = None,
) -> None:
    attrs = f'<rect x="{_num(x)}" y="{_num(y)}" width="{_num(w)}" height="{_num(h)}"'
    if rx:
        attrs += f' rx="{_num(rx)}"'
    attrs += f' fill="{fill}"'
    if stroke:
        attrs += f' stroke="{stroke}" stroke-width="{_num(sw)}"'
        if dash:
            attrs += f' stroke-dasharray="{dash}"'
    parts.append(attrs + "/>")


def _line(
    parts: list[str],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str,
    *,
    sw: float = 1.0,
    dash: str | None = None,
) -> None:
    attrs = (
        f'<line x1="{_num(x1)}" y1="{_num(y1)}" x2="{_num(x2)}" y2="{_num(y2)}" '
        f'stroke="{color}" stroke-width="{_num(sw)}"'
    )
    if dash:
        attrs += f' stroke-dasharray="{dash}"'
    parts.append(attrs + "/>")


def _polyline(
    parts: list[str],
    pts: list[tuple[float, float]],
    color: str,
    *,
    sw: float = 1.6,
    dash: str | None = None,
    join: str = "round",
    cap: str = "round",
    clip: str | None = None,
) -> None:
    d = "M" + " L".join(f"{_num(x)},{_num(y)}" for x, y in pts)
    attrs = f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{_num(sw)}"'
    if join != "miter":
        attrs += f' stroke-linejoin="{join}"'
    if cap != "butt":
        attrs += f' stroke-linecap="{cap}"'
    if dash:
        attrs += f' stroke-dasharray="{dash}"'
    if clip:
        attrs += f' clip-path="url(#{clip})"'
    parts.append(attrs + "/>")


def _poly(
    parts: list[str],
    pts: list[tuple[float, float]],
    fill: str,
    *,
    opacity: float | None = None,
    clip: str | None = None,
) -> None:
    d = "M" + " L".join(f"{_num(x)},{_num(y)}" for x, y in pts) + " Z"
    attrs = f'<path d="{d}" fill="{fill}"'
    if opacity is not None:
        attrs += f' fill-opacity="{_num(opacity)}"'
    if clip:
        attrs += f' clip-path="url(#{clip})"'
    parts.append(attrs + "/>")


def _dot(
    parts: list[str],
    cx: float,
    cy: float,
    r: float,
    fill: str,
    *,
    ring: str | None = None,
    ring_w: float = 2.0,
) -> None:
    if ring:
        parts.append(f'<circle cx="{_num(cx)}" cy="{_num(cy)}" r="{_num(r + ring_w)}" fill="{ring}"/>')
    parts.append(f'<circle cx="{_num(cx)}" cy="{_num(cy)}" r="{_num(r)}" fill="{fill}"/>')


def _text(
    parts: list[str],
    c: dict,
    rd,
    x: float,
    y: float,
    s: str,
    size: float,
    color: str,
    *,
    weight: int = 400,
    anchor: str = "start",
    tabular: bool = False,
    max_w: float | None = None,
) -> float:
    size = max(11.0, float(size))
    fill = rd.text_ink(c, color)
    width = rd.text_width(s, size, weight)
    if max_w is not None and width > max_w + 0.01:
        raise rd.LayoutError(f"{s!r} needs {width:.1f}px, has {max_w:.1f}px")
    attrs = f'<text x="{_num(x)}" y="{_num(y)}" font-size="{_num(size)}" fill="{fill}"'
    if weight != 400:
        attrs += f' font-weight="{weight}"'
    if anchor != "start":
        attrs += f' text-anchor="{anchor}"'
    if tabular:
        attrs += ' class="n"'
    parts.append(f"{attrs}>{escape(s)}</text>")
    return width


def _panel_card(
    parts: list[str],
    theme: str,
    c: dict,
    rd,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str | None = None,
    meta: str | None = None,
    meta_color: str | None = None,
    pad: float = 20.0,
) -> float:
    _rect(parts, x, y, w, h, c["panel"], stroke=_panel_stroke(theme, c), sw=1.0, rx=12)
    if title is None and meta is None:
        return y
    meta_w = 0.0
    if meta:
        meta_w = _text(
            parts,
            c,
            rd,
            x + w - pad,
            y + 27,
            meta,
            11.5,
            meta_color or c["ink3"],
            weight=500 if meta_color else 400,
            anchor="end",
            tabular=True,
        )
    if title:
        _text(
            parts,
            c,
            rd,
            x + pad,
            y + 27,
            title,
            13.5,
            c["ink"],
            weight=600,
            max_w=w - 2 * pad - meta_w - 12,
        )
    div_y = y + 42
    _line(parts, x + pad, div_y, x + w - pad, div_y, c["hair"], sw=1.0)
    return div_y


# ---------------------------------------------------------------------------
# Chart 1: Wave 11 Gain Bridge, Bank Proof & 16-Arm Tornado
# ---------------------------------------------------------------------------


def build_v27_wave11_bridge(theme: str, rd=None) -> str:
    """Build minimalist monograph Wave 11 bridge, bank replacement & 16-arm tornado."""
    rd = _resolve_rd(rd)
    c = rd.THEMES[theme]
    W, H = 1040, 772
    title = "Wave 11 · 16 comparisons + 1 reference"

    v25 = rd.V27_LADDER["V25"]
    v26 = rd.WAVE11_ARMS["V26_J3"]
    d13 = rd.WAVE11_ARMS["V27_J3_D1_D3"]
    d123 = rd.WAVE11_ARMS["V27_J3_D1_D2_D3"]
    v27 = rd.WAVE11_ARMS[rd.WAVE11_WINNER]
    bank_base = rd.WAVE11_ARMS[rd.BANK_BASE]
    no_sem = rd.WAVE11_ARMS[rd.BANK_SWAP]

    desc = (
        "Minimalist two-card Wave 11 ablation figure on a seamless canvas. Left card shows the step-by-step "
        "Mix BPB bridge from Kora v2.5 through Kora v2.6, Soft-Centered Sinkhorn plus Monotonic Tail, Bounded "
        "Control Taper, and Kora v2.7 with Disjoint ZClip, plus the SharedSemBank replacement contrast on D1-D5. "
        "Right card shows all 16 Wave 11 arms sorted by delta Mix BPB against the Kora v2.6 reference."
    )
    parts = _svg_open(f"w11bridge-{theme}", W, H, theme, title, desc, c)
    blue, green, amber, red = c["blue"], c["green"], c["amber"], c["red"]

    _text(parts, c, rd, 32, 40, title, 21.0, c["ink"], weight=700, max_w=W - 64)
    _text(
        parts,
        c,
        rd,
        32,
        63,
        f"RX 7900 XTX · ROCm Pass 3 · {rd.V27_META['tokens_total'] / 1e6:.2f}M targets · "
        f"seed {rd.V27_META['seed']} · zero matrix FLOP increase",
        12.0,
        c["ink3"],
        tabular=True,
        max_w=W - 64,
    )

    # ---- Left Card: Cumulative Bridge & SharedSemBank Contrast ------------
    lx, ly, lw, lh = 32, 86, 472, 634
    div_l = _panel_card(parts, theme, c, rd, lx, ly, lw, lh, "Mix BPB Bridge & Bank Proof", "Mix BPB ↓")
    pad = 20
    inner_l, inner_r = lx + pad, lx + lw - pad

    _text(parts, c, rd, inner_l, div_l + 22, "Cumulative stage", 11.0, c["ink3"], weight=600)
    _text(parts, c, rd, inner_r, div_l + 22, "Mix BPB / Δ", 11.0, c["ink3"], weight=600, anchor="end")

    bx0, bx1 = lx + 218, lx + lw - 102
    sx_w = _lin(0.975, 0.992, bx0, bx1)
    g_top, g_bot = div_l + 34, div_l + 332

    for gv in (0.975, 0.980, 0.985, 0.990):
        gx = sx_w(gv)
        _line(parts, gx, g_top, gx, g_bot, c["hair"], sw=1.0)
        _text(parts, c, rd, gx, g_bot + 16, f"{gv:.3f}", 11.0, c["ink3"], anchor="middle", tabular=True)
    _line(parts, bx0, g_bot, bx1, g_bot, c["axis"], sw=1.1)

    bridge_steps = (
        ("Kora v2.5", "Wave 10 RX v2.5 rerun", None, v25, amber, False),
        ("+ Tail polish (v2.6)", "Reused J3 reference", v25, v26, blue, False),
        ("+ Soft-Center Sinkhorn", "& Monotonic Tail", v26, d13, green, False),
        ("+ Bounded Control Taper", "Control decay 0.015", d13, d123, green, False),
        ("Kora v2.7 (+Disjoint ZClip)", "D1–D4 · Tri-SWA accepted", d123, v27, green, True),
    )
    row_ys = [div_l + 58 + i * 54 for i in range(5)]
    for i, ((t1, t2, prev_v, cur_v, col, is_champ), ry) in enumerate(zip(bridge_steps, row_ys)):
        _text(
            parts,
            c,
            rd,
            inner_l,
            ry - 3,
            t1,
            11.0,
            green if is_champ else c["ink"],
            weight=700 if is_champ else 600,
            max_w=192,
        )
        _text(parts, c, rd, inner_l, ry + 13, t2, 11.0, c["ink3"], max_w=192)
        if prev_v is None:
            x_cur = sx_w(cur_v)
            _line(parts, bx0, ry + 2, x_cur, ry + 2, c["hair"], sw=1.5)
            _dot(parts, x_cur, ry + 2, 4.4, col, ring=c["panel"])
            delta_lbl = "base"
        else:
            x_prev, x_cur = sx_w(prev_v), sx_w(cur_v)
            _line(parts, x_prev, row_ys[i - 1] + 9, x_prev, ry - 5, c["axis"], sw=1.0, dash="3 3")
            bar_x = min(x_prev, x_cur)
            bar_w = max(5.0, abs(x_prev - x_cur))
            _rect(parts, bar_x, ry - 2, bar_w, 8.0, col, rx=4.0)
            _dot(parts, x_cur, ry + 2, 4.4 if is_champ else 3.5, col, ring=c["panel"])
            delta_lbl = rd.signed(cur_v - prev_v, 5)

        _text(
            parts,
            c,
            rd,
            inner_r,
            ry - 3,
            f"{cur_v:.5f}",
            11.5,
            green if is_champ else c["ink"],
            weight=700,
            anchor="end",
            tabular=True,
        )
        _text(
            parts,
            c,
            rd,
            inner_r,
            ry + 13,
            delta_lbl,
            11.0,
            col if prev_v is not None else c["ink3"],
            weight=700 if is_champ else 500,
            anchor="end",
            tabular=True,
        )

    # Bank Replacement Counterfactual Contrast (separated by 1px hairline)
    sep1_y = div_l + 368
    _line(parts, inner_l, sep1_y, inner_r, sep1_y, c["hair"], sw=1.0)
    _text(
        parts,
        c,
        rd,
        inner_l,
        sep1_y + 24,
        f"Control · D1–D5 with bank: {bank_base:.5f}",
        11.0,
        red,
        weight=600,
        max_w=lw - 2 * pad,
    )

    cf_y = sep1_y + 58
    _text(parts, c, rd, inner_l, cf_y - 3, "D1–D5 + bank swap", 11.5, red, weight=700, max_w=192)
    _text(parts, c, rd, inner_l, cf_y + 13, "Larger table + dense FFNs", 11.0, c["ink3"], max_w=192)
    x_base, x_cf = sx_w(bank_base), sx_w(no_sem)
    _dot(parts, x_base, cf_y + 2, 4.0, red, ring=c["panel"])
    _rect(parts, min(x_base, x_cf), cf_y - 2, max(6.0, abs(x_cf - x_base)), 8.0, red, rx=4.0)
    _dot(parts, x_cf, cf_y + 2, 4.0, red, ring=c["panel"])
    _text(parts, c, rd, inner_r, cf_y - 3, f"{no_sem:.5f}", 11.5, red, weight=700, anchor="end", tabular=True)
    _text(
        parts,
        c,
        rd,
        inner_r,
        cf_y + 13,
        f"{rd.signed(no_sem - bank_base, 5)} Mix",
        11.0,
        red,
        weight=600,
        anchor="end",
        tabular=True,
    )

    # Bottom Summary Notes (clean hairline divider, zero nested box)
    sep2_y = sep1_y + 100
    _line(parts, inner_l, sep2_y, inner_r, sep2_y, c["hair"], sw=1.0)
    _dot(parts, inner_l + 4, sep2_y + 28, 3.5, green)
    _text(
        parts,
        c,
        rd,
        inner_l + 16,
        sep2_y + 32,
        f"Wave 10–11: {rd.signed(v27 - v25, 5)} Mix BPB ({v25:.5f} → {v27:.5f})",
        11.0,
        green,
        weight=600,
        tabular=True,
        max_w=lw - 2 * pad - 16,
    )
    _dot(parts, inner_l + 4, sep2_y + 56, 3.5, red)
    _text(
        parts,
        c,
        rd,
        inner_l + 16,
        sep2_y + 60,
        f"D1–D5 swap: {rd.signed(no_sem - bank_base, 5)} Mix · {rd.signed(rd.BANK_WIKI, 5)} Wiki",
        11.0,
        c["ink2"],
        tabular=True,
        max_w=lw - 2 * pad - 16,
    )

    # ---- Right Card: 16-Arm Diverging Tornado Plot -------------------------
    rx, ry_c, rw, rh = 524, 86, 484, 634
    div_r = _panel_card(parts, theme, c, rd, rx, ry_c, rw, rh, "Wave 11 · 16 comparisons", f"ΔMix vs J3 ({v26:.5f})")
    r_in_l, r_in_r = rx + pad, rx + rw - pad

    # Inline category legend
    leg_y = div_r + 22
    lx_cur = r_in_l
    for lbl, col in (("Selected path", green), ("Other contrasts", amber), ("Rejected", red)):
        _dot(parts, lx_cur + 4, leg_y - 4, 3.5, col)
        w_lbl = _text(parts, c, rd, lx_cur + 14, leg_y, lbl, 11.0, c["ink2"], weight=500)
        lx_cur += 14 + max(w_lbl, len(lbl) * 6.8) + 22

    # Tornado coordinates: generous left labels (204px), sleek bars/lollipops (160px), right deltas
    tx0, tx1 = rx + 224, rx + 392
    sx_t = _lin(-0.0088, 0.0094, tx0, tx1)
    x_zero = sx_t(0.0)
    t_top = div_r + 42
    row_h = 28.0
    t_bot = t_top + len(rd.WAVE11_TORNADO) * row_h

    for gv in (-0.008, -0.004, 0.0, 0.004, 0.008):
        gx = sx_t(gv)
        _line(parts, gx, t_top, gx, t_bot, c["axis"] if gv == 0.0 else c["hair"], sw=1.2 if gv == 0.0 else 1.0)
    _line(parts, tx0, t_bot, tx1, t_bot, c["axis"], sw=1.1)

    cat_col = {"win": green, "cf": amber, "killed": red}
    for i, (arm_key, label, cat) in enumerate(rd.WAVE11_TORNADO):
        delta = rd.WAVE11_ARMS[arm_key] - v26
        row_mid = t_top + i * row_h + row_h / 2
        col = cat_col[cat]
        is_champ = i == 0

        # Subtle horizontal hairlines every 4 rows for readability without box clutter
        if i > 0 and i % 4 == 0:
            _line(parts, r_in_l, t_top + i * row_h, r_in_r, t_top + i * row_h, c["hair"], sw=0.8)

        # CRITICAL inspect_svg contract: label once, followed immediately by delta <text>
        _text(
            parts,
            c,
            rd,
            r_in_l,
            row_mid + 4,
            label,
            11.0,
            green if is_champ else c["ink"],
            weight=700 if is_champ else (600 if cat == "win" else 400),
            max_w=198,
        )
        x_end = sx_t(delta)
        bar_x = min(x_zero, x_end)
        bar_w = max(3.0, abs(x_end - x_zero))
        _rect(parts, bar_x, row_mid - 3.0, bar_w, 6.0, col, rx=3.0)
        _dot(parts, x_end, row_mid, 3.6 if is_champ else 3.0, col, ring=c["panel"], ring_w=1.5)
        _text(
            parts,
            c,
            rd,
            r_in_r,
            row_mid + 4,
            rd.signed(delta, 5),
            11.0,
            col,
            weight=700 if is_champ else 600,
            anchor="end",
            tabular=True,
            max_w=64,
        )

    # Tornado axis ticks (spaced cleanly to prevent monospace collisions)
    for gv, glab in ((-0.008, rd.signed(-0.008, 3)), (0.0, "0"), (0.008, rd.signed(0.008, 3))):
        _text(
            parts,
            c,
            rd,
            sx_t(gv),
            t_bot + 18,
            glab,
            11.0,
            c["ink2"] if gv == 0.0 else c["ink3"],
            weight=600 if gv == 0.0 else 400,
            anchor="middle",
            tabular=True,
        )
    _text(parts, c, rd, tx0, t_bot + 38, "← better", 11.0, green, weight=600, anchor="start")
    _text(parts, c, rd, tx1, t_bot + 38, "worse →", 11.0, red, weight=600, anchor="end")

    # Bottom Canvas Provenance Line
    _text(
        parts,
        c,
        rd,
        32,
        H - 18,
        f"J3 reference {v26:.5f} · winner ΔMix {rd.signed(v27 - v26, 5)} · "
        f"95% document CI {rd.ci_label(rd.WAVE11_CI)} · one seed, exploratory",
        11.0,
        c["ink3"],
        tabular=True,
        max_w=W - 64,
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Chart 2: Kora v2.5 Benchmarks & Blackwell Pass 2 Speed
# ---------------------------------------------------------------------------


def build_v25_benchmarks(theme: str, rd=None) -> str:
    """Build minimalist monograph Kora v2.5 benchmarks & Blackwell Pass 2 chart."""
    rd = _resolve_rd(rd)
    c = rd.THEMES[theme]
    W, H = 1040, 764
    title = "Kora v2.5 Benchmarks & Blackwell Pass 2 Speed"

    t0 = rd.V25_256["T0"]
    f0 = rd.V25_256["F0"]
    no_h3 = rd.V25_256["V25_noH3"]
    v25 = rd.V25_256["V25"]
    lambda_pp = rd.V25_256["lambda_pp"]

    f0_curve = rd.V25_CURVES["F0"]
    v25_curve = rd.V25_CURVES["V25"]
    f0_end = f0_curve[-1][1]
    v25_end = v25_curve[-1][1]
    d_curve_end = v25_end - f0_end

    desc = (
        "Minimalist monograph benchmarks for Kora v2.5 on G4 validation at 65.83M targets plus synthetic "
        "Blackwell Pass 2 throughput. Top editorial KPI strip summarizes quality and kernel gains above four "
        "flat hairline panels: 256 MiB quality ladder, validation delta-BPB curve vs Frozen Kora v2, domain "
        "gains, and Blackwell sm_120 throughput."
    )
    clip_id = f"v25bench-clip-{theme}"
    clip_def = f'<clipPath id="{clip_id}"><rect x="606" y="262" width="282" height="154"/></clipPath>'
    parts = _svg_open(f"v25bench-{theme}", W, H, theme, title, desc, c, clips=[clip_def])
    blue, green, amber = c["blue"], c["green"], c["amber"]

    _text(parts, c, rd, 32, 40, title, 21.0, c["ink"], weight=700, max_w=W - 64)
    _text(
        parts,
        c,
        rd,
        32,
        63,
        "G4 validation · 65.83M targets, seed 4829 · kernel speed tests use separate synthetic inputs",
        12.0,
        c["ink3"],
        max_w=W - 64,
    )

    # ---- Top Hairline KPI Strip (1 card, 4 columns, 0 neon stripes) --------
    kx, ky, kw, kh = 32, 84, 976, 94
    _panel_card(parts, theme, c, rd, kx, ky, kw, kh)
    col_w = kw / 4
    kpis = (
        (f"{rd.signed(rd.change(v25, t0), 2)}%", "vs G4 Transformer", f"{t0:.4f} → {v25:.4f} (65.83M)", amber),
        (f"{rd.signed(v25 - f0, 4)} BPB", "vs Frozen Kora v2", "5,000 / 5,000 Mix wins", amber),
        ("185.3K tok/s", "1.394× BF16 speed", "Synthetic F0 · parity checked", blue),
        ("7.93× / 20.84×", "4K FlashDualCopyDoc", "Speed / VRAM ratio · B16", green),
    )
    for i, (val, lbl, sub, acc) in enumerate(kpis):
        cx0 = kx + i * col_w
        if i > 0:
            _line(parts, cx0, ky + 16, cx0, ky + kh - 16, c["hair"], sw=1.0)
        _text(parts, c, rd, cx0 + 20, ky + 36, val, 20.0, acc, weight=700, tabular=True, max_w=col_w - 36)
        _text(parts, c, rd, cx0 + 20, ky + 58, lbl, 12.0, c["ink"], weight=600, max_w=col_w - 36)
        _text(parts, c, rd, cx0 + 20, ky + 76, sub, 11.0, c["ink3"], tabular=True, max_w=col_w - 36)

    # ---- 2x2 Clean Hairline Cards -----------------------------------------
    cw, ch_top, ch_bot = 478, 258, 244
    x_l, x_r = 32, 530
    y_t, y_b = 196, 472
    pad = 20

    # 1. Top-Left: 256 MiB Quality Ladder
    div1 = _panel_card(parts, theme, c, rd, x_l, y_t, cw, ch_top, "256 MiB Quality Ladder", "Mix BPB ↓")
    sx_l = _lin(0.975, 1.115, x_l + 184, x_l + 346)
    g1_top, g1_bot = div1 + 16, div1 + 174
    for gv in (0.98, 1.02, 1.06, 1.10):
        gx = sx_l(gv)
        _line(parts, gx, g1_top, gx, g1_bot, c["hair"], sw=1.0)
        _text(parts, c, rd, gx, g1_bot + 18, f"{gv:.2f}", 11.0, c["ink3"], anchor="middle", tabular=True)
    x_ref = sx_l(t0)
    _line(parts, x_ref, g1_top, x_ref, g1_bot, c["axis"], sw=1.2)

    ladder_rows = (
        ("Transformer · W4", t0, "base", c["ink3"], False),
        ("Frozen Kora v2", f0, f"{rd.signed(rd.change(f0, t0), 2)}%", blue, False),
        ("v2.5 without H3", no_h3, f"{rd.signed(rd.change(no_h3, t0), 2)}%", blue, False),
        ("Kora v2.5", v25, f"{rd.signed(rd.change(v25, t0), 2)}%", amber, True),
    )
    for i, (name, val, pct, col, bold) in enumerate(ladder_rows):
        ry = div1 + 36 + i * 38
        _text(parts, c, rd, x_l + pad, ry + 4, name, 11.5, amber if bold else c["ink"], weight=700 if bold else 500, max_w=160)
        xv = sx_l(val)
        if i > 0:
            bar_x = min(xv, x_ref)
            _rect(parts, bar_x, ry - 3.5, max(4.0, abs(x_ref - xv)), 7.0, col, rx=3.5)
        _dot(parts, xv, ry, 5.0 if bold else 4.0, col, ring=c["panel"])
        _text(
            parts,
            c,
            rd,
            x_l + cw - pad,
            ry + 4,
            f"{val:.4f} ({pct})",
            11.0,
            amber if bold else c["ink2"],
            weight=700 if bold else 500,
            anchor="end",
            tabular=True,
            max_w=118,
        )

    # 2. Top-Right: Validation Curves (Probe Delta-BPB vs Frozen Kora v2)
    div2 = _panel_card(
        parts,
        theme,
        c,
        rd,
        x_r,
        y_t,
        cw,
        ch_top,
        "Validation Curves",
        f"ΔBPB · {f0_end:.4f} → {v25_end:.4f}",
        meta_color=amber,
    )
    gx0, gx1, gy0, gy1 = 606, 888, div2 + 24, div2 + 176
    px_map = _lin(f0_curve[1][0], f0_curve[-1][0], gx0, gx1)
    py_map = _lin(-0.020, 0.002, gy1, gy0)

    for dv in (0.0, -0.010, -0.020):
        yy = py_map(dv)
        if dv != -0.020:
            _line(parts, gx0, yy, gx1, yy, c["hair"], sw=1.0)
        lab = "0.000" if dv == 0.0 else f"{rd.MINUS}{abs(dv):.3f}"
        _text(parts, c, rd, gx0 - 8, yy + 4, lab, 11.0, c["ink3"], anchor="end", tabular=True)
    _line(parts, gx0, gy1, gx1, gy1, c["axis"], sw=1.1)
    for tv, tlab in ((10, "10M"), (30, "30M"), (50, "50M"), (65.83, "66M")):
        xx = px_map(tv)
        _line(parts, xx, gy1, xx, gy1 + 4, c["axis"], sw=1.0)
        _text(parts, c, rd, xx, gy1 + 18, tlab, 11.0, c["ink3"], anchor="middle", tabular=True)

    y_zero = py_map(0.0)
    _line(parts, gx0, y_zero, gx1, y_zero, blue, sw=1.6, dash="5 3")

    deltas = [(t, v25_v - f0_v) for (t, f0_v), (_, v25_v) in zip(f0_curve[1:], v25_curve[1:])]
    pts = [(px_map(t), py_map(d)) for t, d in deltas]
    poly_pts = [(pts[0][0], y_zero)] + pts + [(pts[-1][0], y_zero)]
    _poly(parts, poly_pts, c["amber_fill"], opacity=0.55, clip=clip_id)
    _polyline(parts, pts, amber, sw=2.3, clip=clip_id)

    _dot(parts, gx1, y_zero, 4.0, blue, ring=c["panel"])
    _dot(parts, pts[-1][0], pts[-1][1], 4.2, amber, ring=c["panel"])

    y_v2_lbl = y_zero + 4
    y_v25_lbl = max(pts[-1][1] + 4, y_v2_lbl + 20) if abs(pts[-1][1] - y_zero) < 18 else pts[-1][1] + 4
    _text(parts, c, rd, gx1 + 12, y_v2_lbl, f"v2  {f0_end:.4f}", 11.0, blue, weight=600, tabular=True, max_w=92)
    _text(parts, c, rd, gx1 + 12, y_v25_lbl, f"v2.5 {v25_end:.4f}", 11.0, amber, weight=700, tabular=True, max_w=92)
    _text(
        parts,
        c,
        rd,
        gx1 + 12,
        y_v25_lbl + 16,
        f"({rd.signed(d_curve_end, 4)})",
        11.0,
        amber,
        weight=600,
        tabular=True,
        max_w=92,
    )

    # 3. Bottom-Left: Domain Gains vs Frozen Kora v2
    div3 = _panel_card(parts, theme, c, rd, x_l, y_b, cw, ch_bot, "Domain Gains", "vs Frozen Kora v2")
    dom_bars = (
        ("Code BPB", 1.41, f"{rd.MINUS}1.41%", "0.726", amber),
        ("Repeat-Rare", 1.26, f"{rd.MINUS}1.26%", "0.704", amber),
        ("Held-Out Wiki", 1.14, f"{rd.MINUS}1.14%", "1.461", amber),
        ("LAMBADA EM", lambda_pp, f"{rd.signed(lambda_pp, 2)} pp", "15.6%", green),
    )
    bx_dom, bw_dom = x_l + 150, 178
    for i, (dname, mag, delta_s, end_s, col) in enumerate(dom_bars):
        ry = div3 + 36 + i * 44
        _text(parts, c, rd, x_l + pad, ry + 4, dname, 11.5, c["ink"], weight=600, max_w=120)
        _rect(parts, bx_dom, ry - 4, bw_dom, 8.0, c["hair"], rx=4.0)
        _rect(parts, bx_dom, ry - 4, max(4.0, bw_dom * (mag / 1.55)), 8.0, col, rx=4.0)
        _text(parts, c, rd, x_l + cw - 78, ry + 4, delta_s, 11.5, col, weight=700, anchor="end", tabular=True)
        _text(parts, c, rd, x_l + cw - pad, ry + 4, end_s, 11.0, c["ink3"], anchor="end", tabular=True)

    # 4. Bottom-Right: Blackwell Pass 2 Throughput
    div4 = _panel_card(parts, theme, c, rd, x_r, y_b, cw, ch_bot, "Blackwell Pass 2 Throughput", "sm_120 · synthetic")
    _text(parts, c, rd, x_r + pad, div4 + 20, "BF16 training · 30 steps", 11.0, c["ink3"], weight=600)
    tp_bars = (
        ("BF16 Base", 132.9 / 185.3, "132.9K tok/s", c["neutral"], False),
        ("T1+T2 rerun", 160.4 / 185.3, "160.4K (+21%)", c["ink3"], False),
        ("Pass 2", 1.0, "185.3K (1.394×)", blue, True),
    )
    tx_bar, tw_bar = x_r + 122, 198
    for i, (lbl, frac, val, col, bold) in enumerate(tp_bars):
        ry = div4 + 42 + i * 26
        _text(parts, c, rd, x_r + pad, ry + 4, lbl, 11.0, col if bold else c["ink2"], weight=700 if bold else 500, max_w=94)
        _rect(parts, tx_bar, ry - 4, tw_bar, 8.0, c["hair"], rx=4.0)
        _rect(parts, tx_bar, ry - 4, tw_bar * frac, 8.0, col, rx=4.0)
        _text(
            parts,
            c,
            rd,
            x_r + cw - pad,
            ry + 4,
            val,
            11.0,
            col if bold else c["ink2"],
            weight=700 if bold else 500,
            anchor="end",
            tabular=True,
            max_w=126,
        )

    sep_r = div4 + 114
    _line(parts, x_r + pad, sep_r, x_r + cw - pad, sep_r, c["hair"], sw=1.0)
    _text(parts, c, rd, x_r + pad, sep_r + 22, "4K B16 DualCopyDoc · parity unreported", 11.0, c["ink3"], weight=600)

    fx_bar, fw_bar = x_r + 148, 108
    y_eag = sep_r + 44
    _text(parts, c, rd, x_r + pad, y_eag + 4, "PyTorch Eager", 11.0, c["ink2"], weight=500, max_w=122)
    _rect(parts, fx_bar, y_eag - 4, fw_bar, 8.0, c["neutral"], rx=4.0)
    _text(
        parts,
        c,
        rd,
        x_r + cw - pad,
        y_eag + 4,
        "560.7 ms · 26.3 GiB",
        11.0,
        c["ink2"],
        anchor="end",
        tabular=True,
        max_w=148,
    )

    y_fl = sep_r + 72
    fl_w = max(14.0, fw_bar * (70.73 / 560.66))
    _text(parts, c, rd, x_r + pad, y_fl + 4, "FlashDualCopyDoc", 11.0, green, weight=700, max_w=122)
    _rect(parts, fx_bar, y_fl - 4, fl_w, 8.0, green, rx=4.0)
    _text(parts, c, rd, fx_bar + fl_w + 10, y_fl + 4, "7.93× / 20.84×", 11.0, green, weight=700, max_w=112)
    _text(
        parts,
        c,
        rd,
        x_r + cw - pad,
        y_fl + 4,
        "70.7 ms · 1.26 GiB",
        11.0,
        green,
        weight=600,
        anchor="end",
        tabular=True,
        max_w=140,
    )

    # Bottom Canvas Provenance Line
    _text(
        parts,
        c,
        rd,
        32,
        H - 18,
        f"Wave 9 · 95% CI {rd.ci_label(rd.WAVE9_CI)} · steady / whole tok/s: 168,425 / 142,118 vs 158,720 / 153,955",
        11.0,
        c["ink3"],
        tabular=True,
        max_w=W - 64,
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Chart 3: Learning Curves (Equal Tokens & Equal GPU Wall-Clock)
# ---------------------------------------------------------------------------


def build_learning_curves(theme: str, rd=None) -> str:
    """Build minimalist monograph learning curves vs tokens and vs G4 wall-clock."""
    rd = _resolve_rd(rd)
    c = rd.THEMES[theme]
    W, H = 1040, 576
    tokens = rd.SUMMARY["T0"]["tokens"] / 1e6
    title = f"Training Efficiency: Tokens & GPU Wall-Clock ({tokens:.1f}M Tokens)"

    desc = (
        "Minimalist two-panel learning curves comparing validation Mix BPB on a fixed probe for the Standard "
        "Transformer and four Kora runs against training tokens (0 to 131.8M) and elapsed G4 Blackwell wall-clock "
        "time, with equal-time callouts at 477.6 s and 995.9 s."
    )

    # Plot rectangles inside the two cards (defined upfront for clean clipPaths)
    py0, ph = 126, 332
    y_plot0, y_plot1 = py0 + 62, py0 + ph - 48  # 188 .. 410 (222px tall)
    lx0, lx1 = 96, 424
    rx0, rx1 = 560, 988

    clips = [
        f'<clipPath id="curves-l-{theme}"><rect x="{lx0}" y="{y_plot0 - 2}" width="{lx1 - lx0 + 2}" height="{y_plot1 - y_plot0 + 4}"/></clipPath>',
        f'<clipPath id="curves-r-{theme}"><rect x="{rx0}" y="{y_plot0 - 2}" width="{rx1 - rx0 + 2}" height="{y_plot1 - y_plot0 + 4}"/></clipPath>',
    ]
    parts = _svg_open(f"curves-{theme}", W, H, theme, title, desc, c, clips=clips)

    _text(parts, c, rd, 32, 38, title, 20.5, c["ink"], weight=700, max_w=W - 64)
    _text(
        parts,
        c,
        rd,
        32,
        60,
        "Lower is better · fixed validation probe every 5%, linear interpolation between probes",
        12.0,
        c["ink3"],
        max_w=W - 64,
    )

    # Clean 2-row top legend directly on canvas (zero collision risk in monospace)
    legend_rows = (
        (84, rd.ORDER[:3]),
        (105, rd.ORDER[3:]),
    )
    for leg_y, keys in legend_rows:
        x_cur = 32.0
        for k in keys:
            _polyline(
                parts,
                [(x_cur, leg_y - 4), (x_cur + 22, leg_y - 4)],
                c["series"][k],
                sw=rd.SERIES_W[k],
                dash=rd.SERIES_DASH.get(k),
                cap="butt",
            )
            lbl_col = c["green"] if k == "E4" else (c["blue"] if k == "E1" else c["ink2"])
            w_name = _text(parts, c, rd, x_cur + 30, leg_y, rd.NAMES[k], 11.0, lbl_col, weight=500)
            x_cur += 30 + max(w_name, len(rd.NAMES[k]) * 6.8) + 28

    t_eq = rd.CURVES["T0"][-1][2]
    t_nm = rd.WALL["seconds"]
    d4_eq = rd.interp(rd.CURVES["D4"], 2, t_eq)
    d4_tok = rd.interp(rd.CURVES["D4"], 2, t_eq, 1)
    e1_nm = rd.interp(rd.CURVES["E1"], 2, t_nm)
    e4_nm = rd.CURVES["E4"][-1][3]
    wiki_gap = rd.CURVES["E4"][-1][4] - rd.interp(rd.CURVES["E1"], 2, t_nm, 4)
    t_end = rd.CURVES["E1"][-1][2]
    y_lo, y_hi = 0.90, 1.55

    # ---- Left Card: Validation Mix BPB vs Tokens --------------------------
    _panel_card(
        parts,
        theme,
        c,
        rd,
        32,
        py0,
        476,
        ph,
        f"Validation Mix BPB vs Tokens (0 → {tokens:.1f}M)",
        f"{tokens:.1f}M each",
    )
    sx_l = _lin(0.0, rd.SUMMARY["T0"]["tokens"], lx0, lx1)
    sy = _lin(y_lo, y_hi, y_plot1, y_plot0)

    for i in range(7):
        gv = 0.9 + 0.1 * i
        yy = sy(gv)
        _line(parts, lx0, yy, lx1, yy, c["hair"], sw=1.0)
        _text(parts, c, rd, lx0 - 8, yy + 4, f"{gv:.2f}", 11.0, c["ink3"], anchor="end", tabular=True)
    _line(parts, lx0, y_plot1, lx1, y_plot1, c["axis"], sw=1.1)
    for v in (0, 25, 50, 75, 100, 125):
        xv = sx_l(v * 1e6)
        _line(parts, xv, y_plot1, xv, y_plot1 + 4, c["axis"], sw=1.0)
        _text(parts, c, rd, xv, y_plot1 + 18, f"{v}M" if v else "0", 11.0, c["ink3"], anchor="middle", tabular=True)
    _text(parts, c, rd, (lx0 + lx1) / 2, y_plot1 + 36, "Training tokens", 11.0, c["ink2"], anchor="middle")

    for k in ("C5", "D4", "T0", "E4", "E1"):
        pts = [(sx_l(x), sy(v)) for x, v in rd.enter_from_top([(p[1], p[3]) for p in rd.CURVES[k][1:]], y_hi)]
        _polyline(
            parts,
            pts,
            c["series"][k],
            sw=rd.SERIES_W[k],
            dash=rd.SERIES_DASH.get(k),
            clip=f"curves-l-{theme}",
        )

    # Cleanly de-conflicted end markers & labels
    placed = sorted(((sy(rd.CURVES[k][-1][3]), k) for k in rd.ORDER), reverse=True)
    last_y = None
    for y_true, k in placed:
        y_lab = y_true if last_y is None else min(y_true, last_y - 16)
        last_y = y_lab
        line_col = c["series"][k]
        lbl_col = c["green"] if k == "E4" else (c["blue"] if k == "E1" else c["ink2"])
        _polyline(parts, [(lx1 + 4, y_true), (lx1 + 10, y_true), (lx1 + 16, y_lab)], line_col, sw=1.1)
        _dot(parts, lx1, y_true, 3.6, line_col, ring=c["panel"])
        _text(
            parts,
            c,
            rd,
            lx1 + 19,
            y_lab + 4,
            f"{rd.CURVES[k][-1][3]:.4f}",
            11.0,
            lbl_col,
            weight=600 if k in ("T0", "E1", "E4") else 400,
            tabular=True,
        )

    # ---- Right Card: Validation Mix BPB vs GPU Wall-Clock -----------------
    _panel_card(
        parts,
        theme,
        c,
        rd,
        526,
        py0,
        482,
        ph,
        "Validation Mix BPB vs GPU Wall-Clock",
        "G4 Blackwell",
    )
    sx_r = _lin(0.0, t_end, rx0, rx1)

    for i in range(7):
        yy = sy(0.9 + 0.1 * i)
        _line(parts, rx0, yy, rx1, yy, c["hair"], sw=1.0)
    _line(parts, rx0, y_plot1, rx1, y_plot1, c["axis"], sw=1.1)
    for tv in range(0, 1001, 200):
        xv = sx_r(tv)
        _line(parts, xv, y_plot1, xv, y_plot1 + 4, c["axis"], sw=1.0)
        _text(parts, c, rd, xv, y_plot1 + 18, f"{tv:,}", 11.0, c["ink3"], anchor="middle", tabular=True)
    _text(parts, c, rd, (rx0 + rx1) / 2, y_plot1 + 36, "Elapsed G4 Blackwell time (s)", 11.0, c["ink2"], anchor="middle")

    cy, ch_call = y_plot0 - 8, 74
    for t_mark in (t_eq, t_nm):
        _line(parts, sx_r(t_mark), cy + ch_call, sx_r(t_mark), y_plot1, c["ink3"], sw=1.2, dash="5 4")

    for k in ("C5", "D4", "T0", "E4", "E1"):
        pts = [(sx_r(x), sy(v)) for x, v in rd.enter_from_top([(p[2], p[3]) for p in rd.CURVES[k][1:]], y_hi)]
        _polyline(
            parts,
            pts,
            c["series"][k],
            sw=rd.SERIES_W[k],
            dash=rd.SERIES_DASH.get(k),
            clip=f"curves-r-{theme}",
        )

    for k in rd.ORDER:
        _dot(parts, sx_r(rd.CURVES[k][-1][2]), sy(rd.CURVES[k][-1][3]), 3.5, c["series"][k], ring=c["panel"])
    _dot(parts, sx_r(t_eq), sy(d4_eq), 4.0, c["series"]["D4"], ring=c["panel"])
    _dot(parts, sx_r(t_nm), sy(e1_nm), 4.0, c["series"]["E1"], ring=c["panel"])

    # Clean floating hairline callout tags in upper-right empty space (zero curve overlap)
    callouts = (
        (
            628,
            170,
            f"{t_eq:.1f} s: Transformer",
            (("T0", "Transformer", f"{rd.CURVES['T0'][-1][3]:.4f}"), ("D4", "FastWeight", f"{d4_eq:.4f}")),
            f"{rd.signed(d4_eq - rd.CURVES['T0'][-1][3], 4)} @ {d4_tok / 1e6:.1f}M tok",
        ),
        (
            806,
            184,
            f"{t_nm:.1f} s: No-MTP done",
            (("E4", "No-MTP", f"{e4_nm:.4f}"), ("E1", "Joint MTP", f"{e1_nm:.4f}")),
            f"{rd.signed(e4_nm - e1_nm, 4)} Mix · {rd.signed(wiki_gap, 3)} Wiki",
        ),
    )
    for bx, cw_box, head, rows, foot in callouts:
        _rect(parts, bx, cy, cw_box, ch_call, c["card"], stroke=_panel_stroke(theme, c), sw=1.0, rx=8)
        _text(parts, c, rd, bx + 10, cy + 18, head, 11.0, c["ink"], weight=600, tabular=True, max_w=cw_box - 20)
        for i, (k, name, val) in enumerate(rows):
            yy = cy + 35 + 15 * i
            _polyline(
                parts,
                [(bx + 10, yy - 4), (bx + 24, yy - 4)],
                c["series"][k],
                sw=rd.SERIES_W[k],
                dash=rd.SERIES_DASH.get(k),
                cap="butt",
            )
            _text(parts, c, rd, bx + 28, yy, name, 11.0, c["ink2"], max_w=cw_box - 84)
            _text(parts, c, rd, bx + cw_box - 10, yy, val, 11.0, c["ink"], weight=600, anchor="end", tabular=True)
        _text(parts, c, rd, bx + 10, cy + 66, foot, 11.0, c["ink3"], tabular=True, max_w=cw_box - 20)

    # ---- Bottom Editorial Explanation Strip (flat hairline card) ----------
    opt = sum(rd.OPTIMIZER_FRACTION) / len(rd.OPTIMIZER_FRACTION)
    fast = (rd.THROUGHPUT["moe_global"] / rd.THROUGHPUT["dense"] - 1) * 100
    faster = (rd.THROUGHPUT["moe_swa"] / rd.THROUGHPUT["dense"] - 1) * 100
    ny, nh = 474, 72
    _panel_card(parts, theme, c, rd, 32, ny, W - 64, nh)
    _text(parts, c, rd, 52, ny + 22, "Why MoE trails on wall-clock at 60M scale", 12.0, c["ink"], weight=600)
    _text(
        parts,
        c,
        rd,
        52,
        ny + 41,
        f"At 60M ({rd.ARENA_STEP_TOKENS / 1000:.0f}K tok/step), joint-MTP MoE spends {opt:.0%} of each step in "
        "optimizer (per-expert NorMuon + CWD).",
        11.0,
        c["ink2"],
        max_w=W - 104,
    )
    _text(
        parts,
        c,
        rd,
        52,
        ny + 59,
        f"G4 4K proxy ({rd.THROUGHPUT['step_tokens'] / 1000:.0f}K pos/step): sparse B16×A2 "
        f"+{fast:.1f}–{faster:.1f}% vs dense ({rd.THROUGHPUT['moe_global'] / 1000:.1f}K–"
        f"{rd.THROUGHPUT['moe_swa'] / 1000:.1f}K vs {rd.THROUGHPUT['dense'] / 1000:.1f}K pos/s).",
        11.0,
        c["ink3"],
        tabular=True,
        max_w=W - 104,
    )

    _text(
        parts,
        c,
        rd,
        32,
        H - 12,
        "Data: benchmarks/kora_v23_512, kora_v2_frontier_512, kora_v2_freeze_512 & kora_v2_preflight",
        11.0,
        c["ink3"],
        max_w=W - 64,
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"
