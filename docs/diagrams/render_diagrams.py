"""Generate clean vector SVG architecture diagrams (Light + GitHub Dark) for Kora."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent

THEMES = {
    "light": {
        "bg": "#ffffff",
        "panel": "#f1f5f9",
        "panel_border": "#cbd5e1",
        "panel_green": "#ecfdf5",
        "panel_green_border": "#6ee7b7",
        "panel_amber": "#fffbeb",
        "panel_amber_border": "#fcd34d",
        "panel_purple": "#f5f3ff",
        "panel_purple_border": "#c4b5fd",
        "card": "#ffffff",
        "blue": "#1d6fb8",
        "blue_soft": "#e8f2fc",
        "green": "#059669",
        "green_soft": "#d1fae5",
        "amber": "#d97706",
        "amber_soft": "#fef3c7",
        "purple": "#6d28d9",
        "slate_fill": "#1e293b",
        "slate_text": "#f8fafc",
        "slate_sub": "#cbd5e1",
        "text": "#0f172a",
        "muted": "#475569",
        "subtle": "#64748b",
        "line": "#334155",
        "line_green": "#059669",
        "line_amber": "#d97706",
        "line_blue": "#1d6fb8",
        "rail_a": "#2563eb",
        "rail_b": "#0d9488",
        "tag_bg": "#e2e8f0",
        "tag_text": "#1e293b",
    },
    "dark": {
        "bg": "#0d1117",
        "panel": "#161b22",
        "panel_border": "#30363d",
        "panel_green": "#0d261e",
        "panel_green_border": "#238636",
        "panel_amber": "#271e0d",
        "panel_amber_border": "#9e6a03",
        "panel_purple": "#1e1633",
        "panel_purple_border": "#8957e5",
        "card": "#0d1117",
        "blue": "#58a6ff",
        "blue_soft": "#13233a",
        "green": "#3fb950",
        "green_soft": "#102a1d",
        "amber": "#e3b341",
        "amber_soft": "#2c2210",
        "purple": "#bc8cff",
        "slate_fill": "#21262d",
        "slate_text": "#f0f6fc",
        "slate_sub": "#8b949e",
        "text": "#e6edf3",
        "muted": "#9ea7b3",
        "subtle": "#8b949e",
        "line": "#8b949e",
        "line_green": "#3fb950",
        "line_amber": "#e3b341",
        "line_blue": "#58a6ff",
        "rail_a": "#58a6ff",
        "rail_b": "#39d353",
        "tag_bg": "#21262d",
        "tag_text": "#c9d1d9",
    },
}

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def svg_header(w: int, h: int, c: dict[str, str]) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<defs>",
        f'  <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["line"]}"/></marker>',
        f'  <marker id="arr-g" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["line_green"]}"/></marker>',
        f'  <marker id="arr-a" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["line_amber"]}"/></marker>',
        f'  <marker id="arr-b" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{c["line_blue"]}"/></marker>',
        "</defs>",
        f'<rect width="{w}" height="{h}" fill="{c["bg"]}" rx="12"/>',
    ]


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str = "none", sw: float = 1.5, rx: float = 8, dash: str = "") -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'


def text(x: float, y: float, s: str, fill: str, size: int = 13, weight: str = "400", anchor: str = "start", mono: bool = False) -> str:
    ff = MONO if mono else FONT
    return f'<text x="{x}" y="{y}" fill="{fill}" font-family="{ff}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>'


def line_path(pts: list[tuple[float, float]], color: str, marker: str = "arr", sw: float = 2.0, dash: str = "") -> str:
    d = "M " + " L ".join(f"{x},{y}" for x, y in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    me = f' marker-end="url(#{marker})"' if marker else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{da}{me}/>'


def card(parts: list[str], x: float, y: float, w: float, h: float, title: str, lines: list[str], fill: str, border: str, title_color: str, sub_color: str, title_size: int = 14, sub_size: int = 11.5, sw: float = 1.8) -> None:
    parts.append(rect(x, y, w, h, fill, border, sw=sw, rx=8))
    cx = x + w / 2
    if not lines:
        parts.append(text(cx, y + h / 2 + 5, title, title_color, size=title_size, weight="700", anchor="middle"))
        return
    total_h = title_size + 6 + len(lines) * (sub_size + 4)
    y0 = y + (h - total_h) / 2 + title_size - 1
    parts.append(text(cx, y0, title, title_color, size=title_size, weight="700", anchor="middle"))
    for i, ln in enumerate(lines):
        parts.append(text(cx, y0 + 8 + (i + 1) * (sub_size + 4) - 2, ln, sub_color, size=int(sub_size), weight="500", anchor="middle"))


def build_kora_architecture(theme: str) -> str:
    c = THEMES[theme]
    W, H = 1380, 880
    p = svg_header(W, H, c)

    # Title banner
    p.append(text(36, 44, "The Kora Architecture", c["text"], size=26, weight="800"))
    p.append(text(36, 68, "Tri-Memory Stack  ·  Multi-Stream Hyper-Connections (mHC)  ·  CopyDoc Pointer  ·  Bit-Exact Speculative MTP", c["muted"], size=13, weight="500"))
    p.append(text(W - 36, 44, "KORA v2.3  /  SYSTEM OVERVIEW", c["blue"], size=12, weight="700", anchor="end", mono=True))
    p.append(f'<line x1="36" y1="84" x2="{W - 36}" y2="84" stroke="{c["panel_border"]}" stroke-width="1"/>')

    # =========================================================================
    # LEFT COLUMN: Input -> Early Stack -> Core Multi-Stream Stack (bottom -> top)
    # =========================================================================
    # 1. Input Embedding (bottom left)
    card(
        p, 36, 766, 468, 78,
        "Input Embedding",
        ["Byte-level BPE (32K vocab)  ·  Isolated Digits  ·  BOS Document Mask"],
        c["slate_fill"], c["slate_fill"], c["slate_text"], c["slate_sub"], title_size=15, sub_size=11.5
    )

    # 2. Early Stack panel (L0 - L2)
    p.append(rect(36, 534, 468, 200, c["panel"], c["panel_border"], sw=1.2, rx=10))
    p.append(text(52, 558, "Early Decoder Stack", c["text"], size=14, weight="700"))
    p.append(text(488, 558, "L0–L2  ·  3 layers", c["subtle"], size=11, weight="600", anchor="end", mono=True))

    card(
        p, 56, 658, 428, 60,
        "Kora Multi-Stream Blocks (×2, L0–L1)",
        ["2/4-stream mHC  ·  BOS-Causal CanonConv (k=4)  ·  GQA + 50% pRoPE  ·  ReLU² FFN"],
        c["card"], c["blue"], c["blue"], c["muted"], title_size=13, sub_size=11
    )
    card(
        p, 56, 574, 428, 60,
        "Static Engram Injection #1 (L2)",
        ["Gated bigram + trigram lookup fused into residual streams before L2 block"],
        c["card"], c["green"], c["green"], c["muted"], title_size=13, sub_size=11
    )
    # Arrows: Input -> Early L0-L1 -> L2
    p.append(line_path([(270, 766), (270, 720)], c["line"], "arr"))
    p.append(line_path([(270, 658), (270, 636)], c["line"], "arr"))

    # 3. Core Multi-Stream Stack panel (L3 - L15)
    p.append(rect(36, 108, 468, 394, c["panel"], c["panel_border"], sw=1.2, rx=10))
    p.append(text(52, 132, "Core Multi-Stream Stack", c["text"], size=14, weight="700"))
    p.append(text(488, 132, "L3–L15  ·  13 layers", c["subtle"], size=11, weight="600", anchor="end", mono=True))

    card(
        p, 56, 422, 428, 60,
        "Semantic Read #1 + Blocks (L3–L5)",
        ["L4 reads SharedSemBank via Latin-Square XOR (i ⊕ j)  ·  Broadcast to all mHC streams"],
        c["card"], c["green"], c["green"], c["muted"], title_size=13, sub_size=11
    )
    card(
        p, 56, 336, 428, 62,
        "Middle Multi-Stream Stack (L6–L10)",
        ["L8 reads SharedSemBank (#2)  ·  1.5× Wider ReLU² FFNs (or Kora-MoE experts)"],
        c["card"], c["blue"], c["blue"], c["muted"], title_size=13, sub_size=11
    )
    card(
        p, 56, 250, 428, 62,
        "Late Memory Fusion (L11–L12)",
        ["Static Engram Injection #2 (L12)  +  SharedSemBank Read #3 (L12)"],
        c["card"], c["green"], c["green"], c["muted"], title_size=13, sub_size=11
    )
    card(
        p, 56, 154, 428, 70,
        "Upper Decoder Blocks (×3, L13–L15)",
        ["Optional mirrored U-Net skips (L0..5 → L11..6) & token-dependent Value Residual",
         "Outputs multi-stream hidden states + depth checkpoints"],
        c["card"], c["blue"], c["blue"], c["muted"], title_size=13, sub_size=11
    )

    # Vertical arrows inside Core Stack & Early -> Core
    p.append(line_path([(270, 574), (270, 484)], c["line"], "arr"))
    p.append(line_path([(270, 422), (270, 400)], c["line"], "arr"))
    p.append(line_path([(270, 336), (270, 314)], c["line"], "arr"))
    p.append(line_path([(270, 250), (270, 226)], c["line"], "arr"))

    # =========================================================================
    # CENTER COLUMN: DepthRoute (top) | SharedSemBank (mid) | Static Engram (low) | Optimizer (bottom)
    # =========================================================================
    # 1. DepthRoute + Final RMSNorm (top center)
    card(
        p, 548, 128, 284, 108,
        "DepthRoute + Final Norm",
        ["Aggregates multi-layer checkpoints",
         "Collapses mHC streams → h_final",
         "Applies Final RMSNorm"],
        c["blue_soft"], c["blue"], c["blue"], c["text"], title_size=14, sub_size=11.5, sw=2.0
    )
    # Arrow Core Stack top -> DepthRoute
    p.append(line_path([(484, 184), (546, 184)], c["line"], "arr"))

    # 2. Shared Semantic Bank (mid center — green panel)
    p.append(rect(548, 274, 284, 212, c["panel_green"], c["panel_green_border"], sw=1.6, rx=10))
    p.append(text(690, 300, "Shared Semantic Bank", c["green"], size=15, weight="800", anchor="middle"))
    p.append(text(690, 320, "SharedSemBank  ·  4 × 128 × 128", c["muted"], size=11, weight="600", anchor="middle", mono=True))
    card(
        p, 566, 336, 248, 56,
        "Latin-Square XOR Addressing",
        ["Score(i, j) + u · cos(q1, q2, i ⊕ j)"],
        c["card"], c["green"], c["text"], c["muted"], title_size=12, sub_size=11, sw=1.4
    )
    card(
        p, 566, 406, 248, 62,
        "Loss-Free EMA Balancing",
        ["0.00% dead slots across training",
         "One shared table read at L4, L8, L12"],
        c["card"], c["green"], c["text"], c["muted"], title_size=12, sub_size=11, sw=1.4
    )

    # Clean green connectors from SharedSemBank <-> L4, L8, L12 (solid bus at x=532)
    p.append(line_path([(548, 367), (486, 367)], c["line_green"], "arr-g"))
    p.append(line_path([(548, 367), (530, 367), (530, 452), (486, 452)], c["line_green"], "arr-g"))
    p.append(line_path([(548, 367), (530, 367), (530, 286), (486, 286)], c["line_green"], "arr-g"))

    # 3. Static Engram Tables (lower center — green panel)
    p.append(rect(548, 540, 284, 174, c["panel_green"], c["panel_green_border"], sw=1.6, rx=10))
    p.append(text(690, 566, "Static Engram Tables", c["green"], size=15, weight="800", anchor="middle"))
    p.append(text(690, 586, "O(1) Hash Lookup  ·  0 Attention Cost", c["muted"], size=11, weight="600", anchor="middle", mono=True))
    card(
        p, 566, 602, 248, 94,
        "Bigram & Trigram Memory",
        ["Bigram table:  262,144 × 64",
         "Trigram table: 131,072 × 64",
         "Injected at L2 (early) & L12 (late)"],
        c["card"], c["green"], c["text"], c["muted"], title_size=12, sub_size=11, sw=1.4
    )
    # Green arrow from Static Engram -> L2 (and dashed branch up to L12 via separate bus x=514)
    p.append(line_path([(548, 604), (486, 604)], c["line_green"], "arr-g"))
    p.append(line_path([(548, 604), (514, 604), (514, 266), (486, 266)], c["line_green"], "arr-g", dash="5,4"))

    # 4. Training Engine callout (bottom center)
    p.append(rect(548, 748, 796, 96, c["panel_purple"], c["panel_purple_border"], sw=1.5, rx=10))
    p.append(text(568, 774, "Zero-Inference-Cost Training Engine  (NorMuon + Cautious Weight Decay)", c["purple"], size=14, weight="800"))
    p.append(text(568, 798, "•  Row-normalized Newton-Schulz Muon (NorMuon) + sign-gated Cautious Weight Decay on all trunk matrices", c["text"], size=12, weight="500"))
    p.append(text(568, 822, "•  Cuts 131.8M-token Mix BPB by −0.0189 (0.9800 vs 1.0377 Standard Transformer) with 0 extra inference params, KV, or latency", c["muted"], size=11.5, weight="500"))

    # =========================================================================
    # RIGHT COLUMN: LM Head + CopyDoc + ConfidenceGuard (top/mid) | MTP Speculation (bottom)
    # =========================================================================
    # 1. Final Output Distribution (top right — dark slate hero)
    card(
        p, 876, 108, 456, 86,
        "Calibrated Output Distribution  (LM Head ⊕ CopyDoc)",
        ["P(y)  =  (1 − λ) · P_LM(h)  +  λ · P_CopyDoc(context)",
         "Tied output projection  ·  Exact calibrated token probabilities"],
        c["slate_fill"], c["slate_fill"], c["slate_text"], c["slate_sub"], title_size=14, sub_size=11.5
    )
    # Arrow DepthRoute -> Output Distribution
    p.append(line_path([(832, 152), (874, 152)], c["line"], "arr"))

    # 2. Dynamic Context Copy Panel (mid right — amber panel)
    p.append(rect(876, 224, 456, 240, c["panel_amber"], c["panel_amber_border"], sw=1.6, rx=10))
    p.append(text(894, 248, "Dynamic Context Copy & Guard", c["amber"], size=14, weight="800"))
    p.append(text(1316, 248, "0.25 MiB pointer KV", c["subtle"], size=11, weight="600", anchor="end", mono=True))

    card(
        p, 894, 266, 420, 80,
        "CopyDoc Pointer + Witness Alignment",
        ["Causal attention over tokens in current document (BOS-isolated)",
         "1-token & 2-token match bonuses  ·  −17% Repeat-Rare BPB vs Transformer"],
        c["card"], c["amber"], c["text"], c["muted"], title_size=13, sub_size=11, sw=1.6
    )
    card(
        p, 894, 366, 420, 80,
        "ConfidenceGuard  (Calibrated Residual Gate λ)",
        ["Gates copy weight λ from base LM confidence + pointer entropy",
         "Optional 16-byte online Bayesian guard (+0.91 ≤ +1.0 bit regret bound)"],
        c["card"], c["amber"], c["text"], c["muted"], title_size=13, sub_size=11, sw=1.6
    )
    # Arrow DepthRoute -> CopyDoc -> ConfidenceGuard -> clean return rail at x=1354
    p.append(line_path([(832, 198), (854, 198), (854, 306), (892, 306)], c["line_amber"], "arr-a"))
    p.append(line_path([(1104, 346), (1104, 364)], c["line_amber"], "arr-a"))
    p.append(line_path([(1314, 406), (1356, 406), (1356, 152), (1334, 152)], c["line_amber"], "arr-a"))
    p.append(rect(1344, 270, 24, 22, c["bg"], c["amber"], sw=1.2, rx=4))
    p.append(text(1356, 285, "λ", c["amber"], size=12, weight="800", anchor="middle"))

    # 3. Speculative MTP Panel (lower right — soft blue panel)
    p.append(rect(876, 492, 456, 222, c["panel"], c["panel_border"], sw=1.4, rx=10))
    p.append(text(894, 516, "Speculative Multi-Token Prediction (MTP)", c["blue"], size=14, weight="800"))
    p.append(text(1316, 516, "k=1 or tied k=2", c["subtle"], size=11, weight="600", anchor="end", mono=True))

    card(
        p, 894, 534, 420, 72,
        "Tied MTP Draft Block",
        ["Fuses final hidden state + token embedding → proposes t+2 (and t+3)",
         "Dedicated 1 MiB draft KV cache  ·  Same tied LM head"],
        c["card"], c["blue"], c["blue"], c["muted"], title_size=13, sub_size=11, sw=1.6
    )
    card(
        p, 894, 624, 420, 72,
        "Bit-Exact Verifier & Transactional Rollback (kora-rs)",
        ["88%–94% acceptance on real checkpoints  ·  Rewinds KV, Canon & CopyDoc",
         "Up to 749 tok/s (B1) / 25,544 tok/s (B64) on G4  ·  519 tok/s CPU Q4"],
        c["card"], c["blue"], c["text"], c["muted"], title_size=13, sub_size=11, sw=1.6
    )
    # Arrow from DepthRoute cleanly down into MTP Draft -> Verifier
    p.append(line_path([(832, 214), (846, 214), (846, 570), (892, 570)], c["line_blue"], "arr-b"))
    p.append(line_path([(1104, 606), (1104, 622)], c["line_blue"], "arr-b"))

    p.append("</svg>")
    return "\n".join(p) + "\n"


def build_block_anatomy(theme: str) -> str:
    c = THEMES[theme]
    W, H = 1380, 780
    p = svg_header(W, H, c)

    # Header
    p.append(text(36, 44, "Inside One Decoder Layer: Standard Transformer vs Kora v2.x", c["text"], size=24, weight="800"))
    p.append(text(36, 68, "Same 60.31M total parameters  ·  Identical data & GPU  ·  Kora uses 13.36% fewer inference FLOPs while cutting BPB by −5.57%", c["muted"], size=13, weight="500"))
    p.append(text(W - 36, 44, "BLOCK ANATOMY", c["blue"], size=12, weight="700", anchor="end", mono=True))
    p.append(f'<line x1="36" y1="84" x2="{W - 36}" y2="84" stroke="{c["panel_border"]}" stroke-width="1"/>')

    # =========================================================================
    # LEFT PANEL: Standard Transformer Block
    # =========================================================================
    p.append(rect(36, 108, 480, 638, c["panel"], c["panel_border"], sw=1.4, rx=12))
    p.append(text(56, 138, "Standard Transformer Block", c["text"], size=17, weight="800"))
    p.append(text(56, 158, "Llama / Qwen-style  ·  1 residual stream  ·  138.4M FLOPs/tok", c["muted"], size=11.5, weight="500"))

    # Bottom -> Top flow inside Standard Transformer
    card(p, 136, 672, 280, 48, "Input Residual  x (layer l)", [], c["slate_fill"], c["slate_fill"], c["slate_text"], c["slate_sub"], title_size=13)

    card(p, 136, 560, 280, 74, "Self-Attention Sublayer", ["Pre-RMSNorm  →  GQA (8Q / 4KV)", "Per-head Q/K Norm  +  Full RoPE"], c["card"], c["line"], c["text"], c["muted"], title_size=13, sub_size=11)
    # Add circle 1
    p.append(f'<circle cx="276" cy="518" r="14" fill="{c["card"]}" stroke="{c["line"]}" stroke-width="2"/>')
    p.append(text(276, 523, "+", c["text"], size=16, weight="800", anchor="middle"))

    card(p, 136, 386, 280, 82, "SwiGLU FFN Sublayer", ["Pre-RMSNorm  →  3 dense projections", "down(silu(gate(x)) · up(x))"], c["card"], c["line"], c["text"], c["muted"], title_size=13, sub_size=11)
    # Add circle 2
    p.append(f'<circle cx="276" cy="344" r="14" fill="{c["card"]}" stroke="{c["line"]}" stroke-width="2"/>')
    p.append(text(276, 349, "+", c["text"], size=16, weight="800", anchor="middle"))

    card(p, 136, 250, 280, 52, "Output Residual  x (layer l + 1)", ["Single stream carries all state"], c["slate_fill"], c["slate_fill"], c["slate_text"], c["slate_sub"], title_size=13, sub_size=11)

    # Outcome box at top of left panel
    card(p, 64, 178, 424, 52, "512 MiB Benchmark (131.8M tokens)", ["Mix BPB: 1.0377   ·   Code: 0.7778   ·   Wiki: 1.5331"], c["card"], c["panel_border"], c["muted"], c["text"], title_size=12, sub_size=11.5)

    # Arrows + residual skips
    p.append(line_path([(276, 672), (276, 636)], c["line"], "arr"))
    p.append(line_path([(276, 560), (276, 534)], c["line"], "arr"))
    p.append(line_path([(276, 654), (92, 654), (92, 518), (260, 518)], c["line"], "arr"))
    p.append(line_path([(276, 504), (276, 470)], c["line"], "arr"))
    p.append(line_path([(276, 386), (276, 360)], c["line"], "arr"))
    p.append(line_path([(276, 488), (92, 488), (92, 344), (260, 344)], c["line"], "arr"))
    p.append(line_path([(276, 330), (276, 304)], c["line"], "arr"))

    # =========================================================================
    # RIGHT PANEL: Kora v2.x Multi-Stream Block
    # =========================================================================
    p.append(rect(552, 108, 792, 638, c["panel"], c["blue"], sw=1.8, rx=12))
    p.append(text(574, 138, "Kora v2.x Multi-Stream Block", c["blue"], size=17, weight="800"))
    p.append(text(574, 158, "2 or 4 Doubly-Stochastic mHC Streams  ·  BOS-Causal CanonConv  ·  50% pRoPE  ·  1.5× ReLU²  ·  119.9M FLOPs/tok (−13.4%)", c["muted"], size=11.5, weight="500"))

    # Outcome box at top of right panel
    card(p, 574, 178, 748, 52, "512 MiB Benchmark (131.8M tokens, NorMuon + CWD)", ["Mix BPB: 0.9800 (−5.57%)   ·   Code: 0.7136 (−8.25%)   ·   Wiki: 1.4399 (−6.08%)   ·   Repeat-Rare: −17.0%"], c["blue_soft"], c["blue"], c["blue"], c["text"], title_size=12.5, sub_size=11.5, sw=1.6)

    # Multi-stream vertical highway rails on left side of Right Panel (x=612, 634)
    p.append(line_path([(612, 676), (612, 298)], c["rail_a"], "arr-b", sw=2.8))
    p.append(line_path([(634, 676), (634, 298)], c["rail_b"], "arr-g", sw=2.8))
    p.append(rect(594, 646, 58, 20, c["bg"], c["panel_border"], sw=1.0, rx=4))
    p.append(text(623, 660, "mHC", c["blue"], size=10.5, weight="700", anchor="middle", mono=True))

    # Bottom input card
    card(p, 574, 678, 360, 48, "Input Multi-Stream State  H (layer l)", [], c["slate_fill"], c["slate_fill"], c["slate_text"], c["slate_sub"], title_size=12.5)
    # Top output card
    card(p, 574, 246, 360, 48, "Output Multi-Stream State  H (layer l + 1)", [], c["slate_fill"], c["slate_fill"], c["slate_text"], c["slate_sub"], title_size=12.5)

    # Attention branch (lower half: y = 492..648)
    card(
        p, 690, 560, 396, 86,
        "1. Attention Branch  (CanonConv + GQA + 50% pRoPE)",
        ["mHC Read  →  RMSNorm  →  BOS-Causal CanonConv (k=4)",
         "GQA (8Q / 4KV)  +  QK-Norm  +  50% Partial RoPE (16/32 pairs)"],
        c["card"], c["blue"], c["blue"], c["muted"], title_size=12.5, sub_size=11, sw=1.7
    )
    card(
        p, 690, 496, 396, 46,
        "mHC Doubly-Stochastic Mix & Write  (‖M‖₂ ≤ 1)",
        ["H ← M · H + w ⊗ y    (exact [[p, 1−p], [1−p, p]] or Sinkhorn)"],
        c["blue_soft"], c["blue"], c["text"], c["muted"], title_size=11.5, sub_size=10.5, sw=1.5
    )

    # FFN branch (upper half: y = 316..466)
    card(
        p, 690, 380, 396, 84,
        "2. FFN Branch  (CanonConv + 1.5× Wider ReLU²)",
        ["mHC Read  →  RMSNorm  →  BOS-Causal CanonConv (k=4)",
         "down(relu(up(x))²)  — 2 GEMMs (faster & stronger than SwiGLU!)"],
        c["card"], c["blue"], c["blue"], c["muted"], title_size=12.5, sub_size=11, sw=1.7
    )
    card(
        p, 690, 316, 396, 46,
        "mHC Doubly-Stochastic Mix & Write  (‖M‖₂ ≤ 1)",
        ["H ← M · H + w ⊗ y    (stable multi-stream routing across layers)"],
        c["blue_soft"], c["blue"], c["text"], c["muted"], title_size=11.5, sub_size=10.5, sw=1.5
    )

    # Right-side tap cards (x=1118..1322): Tri-Memory & Optional MoE / U-Net
    card(
        p, 1118, 520, 204, 114,
        "Tri-Memory Taps",
        ["L2 & L12: Static Engram",
         "L4, L8, L12: SharedSemBank",
         "(Latin-Square XOR i ⊕ j)",
         "Broadcast to all streams"],
        c["panel_green"], c["green"], c["green"], c["text"], title_size=12.5, sub_size=10.5, sw=1.6
    )
    card(
        p, 1118, 356, 204, 116,
        "Optional Track B",
        ["Kora-MoE FFN (L2–L9):",
         "1 Shared + 12 Routed",
         "Top-2 · Loss-Free EMA",
         "Fused CPU AVX-512"],
        c["panel_amber"], c["amber"], c["amber"], c["text"], title_size=12.5, sub_size=10.5, sw=1.6
    )

    # Connectors between mHC rails and branches
    # Rails -> Attention Branch
    p.append(line_path([(634, 603), (688, 603)], c["line_blue"], "arr-b"))
    p.append(line_path([(888, 560), (888, 544)], c["line_blue"], "arr-b"))
    p.append(line_path([(690, 519), (638, 519)], c["line_blue"], "arr-b"))
    # Rails -> FFN Branch
    p.append(line_path([(634, 422), (688, 422)], c["line_blue"], "arr-b"))
    p.append(line_path([(888, 380), (888, 364)], c["line_blue"], "arr-b"))
    p.append(line_path([(690, 339), (638, 339)], c["line_blue"], "arr-b"))
    # Side taps
    p.append(line_path([(1118, 586), (1088, 586)], c["line_green"], "arr-g", dash="4,3"))
    p.append(line_path([(1118, 418), (1088, 418)], c["line_amber"], "arr-a", dash="4,3"))

    # Bottom right summary caption
    card(p, 964, 678, 358, 48, "Identical KV Cache Footprint", ["13.25 MiB BF16 KV (main + CopyDoc + MTP)  ·  0 extra KV for mHC"], c["card"], c["panel_border"], c["text"], c["muted"], title_size=12, sub_size=10.5)

    p.append("</svg>")
    return "\n".join(p) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        (OUT / f"kora_architecture_{theme}.svg").write_text(build_kora_architecture(theme), encoding="utf-8")
        (OUT / f"kora_block_anatomy_{theme}.svg").write_text(build_block_anatomy(theme), encoding="utf-8")
    print("Generated 4 SVG diagrams in", OUT)


if __name__ == "__main__":
    main()
