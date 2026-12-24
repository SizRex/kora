"""Print-ready English figures for real runs and clearly marked synthetic CPU fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

from v10_contract import NAMES, REFERENCE

PRIMARY = NAMES[1]
LABELS = ("Dense 60M", "MoE 107M / A60M", "MoE 60M / A48M", "Dense 107M")
DARK = ("#8db7ff", "#53e0bb", "#ffae65", "#d0a6ff")
LIGHT = ("#2157a5", "#00715c", "#b04b06", "#7d43ae")
SIZE = (2160, 1215)


def blend(a, b, weight):
    return tuple((1 - weight) * x + weight * y for x, y in zip(to_rgb(a), to_rgb(b), strict=True))


def contrast(ci, name, reference):
    """Orient every existing paired bootstrap interval as candidate minus reference."""
    if name == reference:
        return 0.0, 0.0, 0.0
    reverse = NAMES.index(name) < NAMES.index(reference)
    a, b = (reference, name) if reverse else (name, reference)
    row = ci["comparisons"][a + "_minus_" + b[:2]]["weighted"]["bpb"]
    lo, hi = row["ci95"]
    return (-row["delta"], -hi, -lo) if reverse else (row["delta"], lo, hi)


class Sheet:
    def __init__(self, names, dark, synthetic, count):
        self.names = names
        self.dark = dark
        self.synthetic = synthetic
        self.count = count
        self.bg, self.ink, self.mute, self.rule = (
            ("#0d1117", "#edf3fa", "#a4b1c2", "#303a48")
            if dark
            else ("#ffffff", "#142238", "#526277", "#d8dfe8")
        )
        self.colors = dict(zip(NAMES, DARK if dark else LIGHT, strict=True))
        self.ref = REFERENCE if REFERENCE in names else None
        self.pair = self.ref is not None and PRIMARY in names
        self.n = len(names)
        self.dy = min(0.13, 0.548 / self.n)
        self.ys = [0.432 + ((self.n - 1) / 2 - i) * self.dy for i in range(self.n)]

    def text(self, x, y, label, size=11, color=None, weight="normal", align="left", **kw):
        return self.fig.text(
            x,
            y,
            label,
            color=color or self.ink,
            fontsize=size,
            fontweight=weight,
            ha=align,
            va="center",
            **kw,
        )

    def rect(self, x, y, w, h, color):
        self.fig.add_artist(
            Rectangle((x, y), w, h, transform=self.fig.transFigure, fc=color, ec="none", zorder=-1)
        )

    def line(self, a, b, y, color=None, width=0.9):
        self.fig.add_artist(
            Line2D(
                [a, b],
                [y, y],
                linewidth=width,
                color=color or self.rule,
                transform=self.fig.transFigure,
            )
        )

    def header(self, page, title, caption, focus):
        self.fig = Figure(figsize=(15, 8.4375), dpi=144, facecolor=self.bg)
        FigureCanvasAgg(self.fig)
        self.text(
            0.045,
            0.941,
            "KORA    /    TRACK B       +       STEP 14",
            11,
            self.colors[REFERENCE],
            "bold",
        )
        label = "SYNTHETIC CPU AUDIT" if self.synthetic else "G4 BLACKWELL"
        self.text(
            0.955,
            0.941,
            f"{label}     /     {self.count:,} TARGETS PER MODEL",
            10,
            self.mute,
            "bold",
            "right",
        )
        self.text(0.045, 0.864, title, 25, weight="bold")
        if self.pair and focus:
            self.text(
                0.955,
                0.871,
                "M1 minus M0     " + focus,
                13,
                self.colors[REFERENCE],
                "bold",
                "right",
            )
        self.text(0.045, 0.801, caption, 11.5, self.mute)
        self.line(0.045, 0.955, 0.111)
        footer = (
            "Generated English fixtures only. CPU timings are diagnostic."
            if self.synthetic
            else "One seed. Compare independent replications before drawing conclusions."
        )
        self.text(0.045, 0.065, footer, 10.5, self.mute)
        self.text(
            0.955,
            0.065,
            f"PAIRED ARENA     /     {page:02d}   OF   06",
            10,
            self.mute,
            "bold",
            "right",
        )

    def labels(self):
        self.text(0.05, 0.737, "Model", 11, self.mute, "bold")
        self.line(0.045, 0.955, 0.707)
        for i, (name, y) in enumerate(zip(self.names, self.ys, strict=True)):
            color = self.colors[name]
            if name in (REFERENCE, PRIMARY):
                self.rect(
                    0.045,
                    y - self.dy * 0.45,
                    0.91,
                    self.dy * 0.90,
                    blend(self.bg, color, 0.092 if self.dark else 0.06),
                )
            elif i % 2 == 0:
                self.rect(
                    0.045, y - self.dy * 0.45, 0.91, self.dy * 0.90, blend(self.bg, self.rule, 0.18)
                )
            self.rect(0.045, y - self.dy * 0.23, 0.003, self.dy * 0.46, color)
            self.text(0.057, y, name[:2], 12.2, color, "bold")
            self.text(
                0.091,
                y,
                LABELS[NAMES.index(name)],
                11.4,
                weight="bold" if name in (REFERENCE, PRIMARY) else "normal",
            )

    def columns(self, start, columns, *, heat=False):
        width = (0.955 - start) / len(columns)
        for j, (label, values, fmt, direction) in enumerate(columns):
            x = start + (j + 0.5) * width
            self.text(x, 0.737, label, 10.7, self.mute, "bold", "center")
            good = [v for v in values if v is not None]
            span = max(good) - min(good) if good else 0
            for y, v in zip(self.ys, values, strict=True):
                best = False
                if v is not None and span > 1e-12 and direction:
                    rank = (v - min(good)) / span
                    quality = rank if direction > 0 else 1.0 - rank
                    best = quality > 0.999999
                    if heat:
                        color = blend(
                            self.bg,
                            self.colors[REFERENCE],
                            0.04 + (0.34 if self.dark else 0.21) * quality,
                        )
                        self.rect(
                            x - width * 0.46,
                            y - 0.36 * self.dy,
                            width * 0.92,
                            0.72 * self.dy,
                            color,
                        )
                value = format(v, fmt) if v is not None else "N/A"
                self.text(
                    x,
                    y,
                    value,
                    11.2,
                    self.colors[REFERENCE] if best else (self.ink if v is not None else self.mute),
                    "bold" if best else "normal",
                    "center",
                    fontfamily="DejaVu Sans Mono",
                )

    def bars(self, end, label, values, *, floor=0.0, fmt=".2f"):
        left = 0.278
        self.text(left, 0.737, label, 10.7, self.mute, "bold")
        high = max(max(values), floor + 1e-12)
        for name, y, z in zip(self.names, self.ys, values, strict=True):
            size = max(0.0, (z - floor) / (high - floor)) * (end - left - 0.088)
            self.rect(left, y - 0.007, end - left - 0.088, 0.014, blend(self.bg, self.rule, 0.66))
            self.rect(left, y - 0.007, size, 0.014, self.colors[name])
            self.text(
                end - 0.013, y, format(z, fmt), 11.2, align="right", fontfamily="DejaVu Sans Mono"
            )

    def forest(self, end, ci):
        left = 0.276
        intervals = [contrast(ci, name, self.ref) for name in self.names]
        span = max(1e-7, max(abs(x) for r in intervals for x in r))
        self.text(left, 0.737, "Mix delta, 95% CI", 10.7, self.mute, "bold")
        self.text(end - 0.015, 0.737, "Delta vs M0", 10.7, self.mute, "bold", "right")
        zero = (left + end - 0.098) / 2
        scale = (end - left - 0.106) / (2 * span)
        top = 0.691
        self.rect(zero - 0.00052, 0.153, 0.00104, top - 0.153, self.rule)
        for name, y, (delta, lo, hi) in zip(self.names, self.ys, intervals, strict=True):
            color = self.colors[name]
            self.line(zero + scale * lo, zero + scale * hi, y, color, 2.4)
            self.fig.add_artist(
                Line2D(
                    [zero + scale * delta],
                    [y],
                    marker="o",
                    markersize=7,
                    markeredgecolor=self.bg,
                    color=color,
                    transform=self.fig.transFigure,
                )
            )
            self.text(
                end - 0.012,
                y,
                f"{delta:+.5f}" if name != REFERENCE else "ref",
                10.8,
                color,
                "bold",
                "right",
                fontfamily="DejaVu Sans Mono",
            )

    def save(self, folder, kind):
        name = "v10_" + kind + ("_dark" if self.dark else "") + ".png"
        self.fig.savefig(
            folder / name, dpi=144, facecolor=self.bg, metadata={"Software": "Kora MoE"}
        )
        self.fig.clear()

    def health(self, rows):
        routed = [
            (name, row["train"])
            for name, row in zip(self.names, rows, strict=True)
            if row["train"]["moe_health"]["applicable"]
        ]
        self.header(
            3,
            "Expert routing health",
            (
                "Cells show cumulative assignments relative to each layer's mean. Blue is below 1.00, amber is above. Summary statistics use individual steps."
                if routed
                else "The selected dense controls have no routed experts. The chart shows ReLU2 width per decoder layer."
            ),
            "",
        )
        if not routed:
            self.labels()
            self.columns(
                0.255,
                [
                    (f"L{i}", [int(row["cost"]["ffn_widths"].split()[i]) for row in rows], ",d", 0)
                    for i in range(12)
                ],
            )
            return
        gap = 0.037
        width = (0.91 - gap * (len(routed) - 1)) / len(routed)
        for index, (name, train) in enumerate(routed):
            left = 0.045 + index * (width + gap)
            right = left + width
            d = train["moe_health"]
            accent = self.colors[name]
            self.text(
                left, 0.731, name[:2] + "   " + LABELS[NAMES.index(name)], 13.2, accent, "bold"
            )
            self.text(
                right,
                0.731,
                f"{'tiled BMM' if train['dispatch'].get('layout') == 'tiled' else train['dispatch']['path']}   /   {d['retries']:,} retries",
                10.1,
                self.mute,
                "bold",
                "right",
            )
            self.line(left, right, 0.704)
            stats = [
                ("Max / avg", f"{d['mean_step_max_mean']:.2f}"),
                ("Load CV", f"{d['mean_step_cv']:.3f}"),
                ("Effective", f"{d['mean_step_effective']:.2f} / 12"),
                ("Dead", f"{d['dead_after_warmup']} / 96"),
                ("Churn", f"{d['router_churn']:.1%}" if d["router_churn"] is not None else "N/A"),
            ]
            for j, (label, value) in enumerate(stats):
                x = left + (j + 0.5) * width / len(stats)
                self.text(x, 0.666, label, 10.1, self.mute, "bold", "center")
                self.text(x, 0.624, value, 11.6, self.ink, "bold", "center")
            start = left + 0.031
            step = (right - start) / 12
            for j in range(12):
                self.text(
                    start + (j + 0.5) * step, 0.568, f"E{j}", 9.2, self.mute, "bold", "center"
                )
            for i, (layer, values) in enumerate(d["layers"].items()):
                y = 0.528 - i * 0.039
                self.text(left + 0.011, y, "L" + layer, 9.7, self.mute, "bold", "center")
                total = sum(values["counts"])
                for j, n in enumerate(values["counts"]):
                    ratio = 12 * n / total
                    shade = "#4a90df" if ratio < 1 else "#e89926"
                    amount = min(1.0, abs(ratio - 1) * 2.0)
                    fill = blend(self.bg, shade, 0.066 + (0.44 if self.dark else 0.37) * amount)
                    self.rect(start + step * j + 0.0007, y - 0.0175, step - 0.0014, 0.035, fill)
                    self.text(
                        start + (j + 0.5) * step,
                        y,
                        f"{ratio:.2f}",
                        9.3,
                        self.ink,
                        "bold" if n == 0 or ratio >= 2.0 else "normal",
                        "center",
                        fontfamily="DejaVu Sans Mono",
                    )
            self.line(left, right, 0.214)
            self.text(left, 0.175, f"Shared RMS   {d['shared_rms']:.4f}", 10.2, self.ink, "bold")
            self.text(
                left + width * 0.50,
                0.175,
                f"Routed RMS   {d['routed_rms']:.4f}",
                10.2,
                self.ink,
                "bold",
                "center",
            )
            self.text(
                right,
                0.175,
                f"Padding   {d['padding_fraction']:.1%}",
                10.2,
                self.mute,
                "normal",
                "right",
            )

    def curves(self, rows):
        series = [r["train"]["validation"] for r in rows]
        # A long preflight in a different arm must not shrink or invalidate the primary comparison.
        paired = series[:2] if self.pair else series
        shared = min(v[-1]["seconds"] for v in paired)
        overlap = max(v[0]["seconds"] for v in paired) <= shared
        ymax = max(row["mix_bpb"] for v in series for row in v)
        ymin = min(row["mix_bpb"] for v in series for row in v)
        pad = max(0.001, (ymax - ymin) * 0.08)
        for j, field in enumerate(("tokens", "seconds")):
            left = (0.086, 0.56)[j]
            ax = self.fig.add_axes([left, 0.278, 0.387, 0.382], facecolor=self.bg)
            self.text(left, 0.723, ("Equal tokens", "Equal elapsed time")[j], 13.5, weight="bold")
            ax.tick_params(
                axis="both", which="both", colors=self.mute, labelsize=10, length=0, pad=6
            )
            ax.grid(axis="y", color=self.rule, linewidth=0.8)
            ax.set_axisbelow(True)
            for edge in ax.spines.values():
                edge.set_visible(False)
            ax.set_ylim(ymin - pad, ymax + pad)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.3f}"))
            ax.xaxis.set_major_locator(MaxNLocator(5))
            maximum = max(v[-1][field] for v in series)
            scale = (1e6 if self.count > 1e6 else 1e3) if j == 0 else 1.0
            units = (
                "Training targets (millions)" if scale == 1e6 else "Training targets (thousands)"
            )
            ax.set_xlabel(
                units if j == 0 else "Synchronized wall time (seconds)",
                color=self.mute,
                labelpad=10,
                fontsize=10.6,
            )
            ax.set_ylabel("Mix BPB", color=self.mute, labelpad=7, fontsize=10.6)
            ax.set_xlim(0, maximum * 1.025 / scale)
            note = ""
            if j and self.n > 1:
                if overlap:
                    ax.axvline(
                        shared, color=self.mute, alpha=0.72, linewidth=1, linestyle=(0, (3, 3))
                    )
                    note = f"Common time   {shared:,.2f} s"
                    if self.pair:
                        baseline, candidate = [
                            np.interp(
                                shared, [v["seconds"] for v in curve], [v["mix_bpb"] for v in curve]
                            )
                            for curve in paired
                        ]
                        note = f"At {shared:,.2f} s    {candidate - baseline:+.5f} BPB"
                else:
                    note = "No shared observation window"
            elif not j and self.pair:
                delta = paired[1][-1]["mix_bpb"] - paired[0][-1]["mix_bpb"]
                note = f"At {self.count:,}    {delta:+.5f} BPB"
            self.text(left + 0.387, 0.722, note, 10.2, self.mute, align="right")
            for idx in reversed(range(self.n)):
                name = self.names[idx]
                values = series[idx]
                primary = name in (REFERENCE, PRIMARY)
                style = ("--", "-", "-", "-.", ":", "--", "-")[NAMES.index(name)]
                marker = ("s", "o", "v", "D", "p", "^", "X")[NAMES.index(name)]
                ax.plot(
                    [v[field] / scale for v in values],
                    [v["mix_bpb"] for v in values],
                    color=self.colors[name],
                    linewidth=2.3 if primary else 1.4,
                    linestyle=style,
                    marker=marker,
                    markersize=4.3 if primary else 3.4,
                    alpha=1.0 if primary else 0.86,
                    markeredgewidth=0.0,
                )
        # Match the legend to the trace styles, including coincident seed controls.
        centers = np.linspace(0.126, 0.874, self.n) if self.n > 1 else [0.5]
        for x, name in zip(centers, self.names, strict=True):
            idx = NAMES.index(name)
            label = LABELS[idx]
            self.text(x, 0.147, f"{name[:2]}  {label}", 10.2, self.colors[name], "bold", "center")


def plot(folder, results, ci, *, synthetic=False):
    """Allow arbitrary contender order and subsets. Never fabricate a missing reference."""
    folder = Path(folder)
    names = [name for name in NAMES if name in results]
    if not names or len(names) != len(results):
        raise ValueError("unknown or empty model set")
    rows = [results[name] for name in names]
    if any(bool(r.get("synthetic", False)) != synthetic for r in rows):
        raise ValueError("mixed or mislabeled evidence")
    counts = {r["train"]["tokens"] for r in rows}
    if len(counts) != 1:
        raise ValueError("mismatched token budgets")
    (count,) = counts

    def col(get):
        return [get(r) for r in rows]

    def focus(get, fmt, unit):
        if PRIMARY not in names or REFERENCE not in names:
            return ""
        delta = get(results[PRIMARY]) - get(results[REFERENCE])
        return f"{delta:{fmt}} {unit}"

    for dark in (False, True):
        s = Sheet(names, dark, synthetic, count)
        s.header(
            1,
            "Validation quality",
            (
                "Lower is better. Intervals use 5,000 paired document resamples. Rare counts repeated rare targets."
                if s.ref
                else "Lower is better. Absolute scores are shown because M0 is absent."
            ),
            focus(lambda r: r["weighted_bpb"], "+.5f", "Mix BPB"),
        )
        s.labels()
        if s.ref:
            s.forest(0.54, ci)
        else:
            s.bars(0.54, "Mix BPB", col(lambda r: r["weighted_bpb"]), fmt=".5f")
        s.columns(
            0.54,
            [
                ("Mix", col(lambda r: r["weighted_bpb"]), ".5f", -1),
                ("Code", col(lambda r: r["domains"]["code"]["bpb"]), ".5f", -1),
                ("Wiki", col(lambda r: r["domains"]["wiki"]["bpb"]), ".5f", -1),
                ("Rare", col(lambda r: r["rare_bpb"]), ".5f", -1),
                ("Wiki rare", col(lambda r: r["domains"]["wiki"]["rare_bpb"]), ".5f", -1),
            ],
        )
        s.save(folder, "bpb")

        unit = 1.0 if synthetic else 1000.0
        speed = "tokens/s" if synthetic else "k tokens/s"
        s.header(
            2,
            "Training efficiency",
            "Steady throughput excludes warmup and validation. Wall time includes setup and probes. KV includes the draft.",
            focus(lambda r, unit=unit: r["train"]["tok_s"] / unit, "+,.1f", speed),
        )
        s.labels()
        s.bars(
            0.565,
            "Steady " + speed,
            col(lambda r, unit=unit: r["train"]["tok_s"] / unit),
            fmt=",.1f",
        )
        columns = [
            ("Wall, s", col(lambda r: r["train"]["seconds"]), ",.2f", -1),
            ("All " + speed, col(lambda r, unit=unit: r["train"]["all_tok_s"] / unit), ",.1f", 1),
            ("MFLOPs/t", col(lambda r: r["cost"]["matrix_plus_conv_token"] / 1e6), ".2f", -1),
            ("KV, MiB", col(lambda r: r["cost"]["kv_all_bf16_bytes"] / 2**20), ".2f", -1),
        ]
        if not synthetic:
            columns[1] = (
                "Peak GiB",
                col(lambda r: r["train"]["peak_vram_bytes"] / 2**30),
                ".2f",
                -1,
            )
        s.columns(0.565, columns)
        s.save(folder, "efficiency")

        s.health(rows)
        s.save(folder, "moe_health")

        s.header(
            4,
            "One-step drafting",
            "Acceptance uses greedy verification by the main model. Teacher accuracy uses the true previous token.",
            focus(lambda r: 100 * r["draft"]["first_rate"], "+.2f", "pp accepted"),
        )
        s.labels()
        s.bars(0.57, "Accepted proposals", col(lambda r: r["draft"]["first_rate"]), fmt=".2%")
        s.columns(
            0.57,
            [
                ("Prefixes", col(lambda r: r["draft"]["prefixes"]), ",d", 0),
                ("Accepted", col(lambda r: r["draft"]["first_accepted"]), ",d", 1),
                ("Teacher", col(lambda r: r["draft"]["t_plus_2"]["accuracy"]), ".2%", 1),
                (
                    "Tokens/call",
                    col(lambda r: r["draft"]["mean_tokens_per_verification"]),
                    ".3f",
                    1,
                ),
            ],
        )
        s.save(folder, "draft")

        s.header(
            5,
            "Downstream tasks",
            "Higher accuracy is better. The two code tasks use reference BPB, where lower is better. No code is executed.",
            focus(lambda r: 100 * r["benchmarks"]["arc"]["acc_norm"], "+.2f", "pp ARC"),
        )
        s.labels()
        s.columns(
            0.26,
            [
                (
                    label,
                    col(lambda r, key=key, metric=metric: r["benchmarks"][key][metric]),
                    fmt,
                    goal,
                )
                for key, metric, label, fmt, goal in (
                    ("arc", "acc_norm", "ARC norm", ".2%", 1),
                    ("hella", "acc_norm", "HellaSwag norm", ".2%", 1),
                    ("piqa", "acc_norm", "PIQA norm", ".2%", 1),
                    ("lambada", "exact", "LAMBADA", ".2%", 1),
                    ("human", "bpb", "HumanEval", ".4f", -1),
                    ("mbpp", "bpb", "MBPP", ".4f", -1),
                )
            ],
            heat=True,
        )
        s.save(folder, "benchmarks")

        s.header(
            6,
            "Learning curves",
            (
                "Panel deltas show M1 minus M0 on fixed prefixes. The time estimate interpolates between measured probes."
                if s.pair
                else "Lower is better. Wall time includes preflight, compilation and fixed validation passes."
            ),
            focus(lambda r: r["weighted_bpb"], "+.5f", "full Mix BPB"),
        )
        s.curves(rows)
        s.save(folder, "learning_curve")
