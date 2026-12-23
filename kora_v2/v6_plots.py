"""Four headless figures. Synthetic audit plots carry a permanent, visible label."""
from pathlib import Path
import numpy as np

from v6_contract import NAMES, PLOTS

INK = "#162c45"
MUTED = "#536b81"
GRID = "#dbe6ef"
PALETTE = ("#687e92", "#2c7ca4", "#c4842c", "#128575", "#2850ba", "#9250ae")


def plot(out, models, ci, *, synthetic=False):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    names = [name for name in NAMES if name in models]
    rows = [models[name] for name in names]
    ids = [name[:2] for name in names]
    colors = [PALETTE[NAMES.index(name)] for name in names]
    y = np.arange(len(names))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlesize": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    def frame(title, subtitle, width=12.4, height=6.6):
        fig = plt.figure(figsize=(width, height))
        fig.text(.055, .932, title, size=20, weight="bold", va="top")
        fig.text(.055, .853, subtitle, size=10.4, color=MUTED, va="top")
        mark = "SYNTHETIC  /  CPU" if synthetic else "KORA V2  /  ARENA"
        fig.text(.955, .925, mark, size=10, color="#a04d20" if synthetic else "#24776a",
                 weight="bold", ha="right", va="top")
        fig.text(.055, .033, "     ".join(name.replace("_", " ") for name in names),
                 color=MUTED, size=8.5)
        return fig

    def save(fig, idx):
        fig.savefig(out/PLOTS[idx], dpi=160, metadata={"Software": "Kora v2 Arena"})
        plt.close(fig)

    def heat(ax, values, labels, title, fmt, *, symmetric=False, limits=None):
        a = np.array(values, dtype=float)
        finite = a[np.isfinite(a)]
        if not len(finite):
            ax.set_axis_off()
            ax.text(.5, .5, "No measurements", ha="center", va="center", transform=ax.transAxes)
            return
        if symmetric:
            scale = max(float(np.max(np.abs(finite))), 1e-8)
            lo, hi = limits or (-scale, scale)
            cmap = LinearSegmentedColormap.from_list("gain", ["#af452a", "#f7f9fa", "#0c7461"])
        else:
            lo, hi = limits or (float(finite.min()), float(finite.max())+1e-10)
            cmap = LinearSegmentedColormap.from_list("values", ["#edf6fa", "#85c7d7", "#234f8b"])
        ax.imshow(a, cmap=cmap, vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(len(labels)), labels)
        ax.xaxis.tick_top()
        ax.set_yticks(y, ids)
        ax.tick_params(length=0, pad=8)
        ax.set_title(title, loc="left", pad=15)
        for i, row in enumerate(a):
            for j, v in enumerate(row):
                dark = abs(v)/hi > .62 if symmetric else (v-lo)/(hi-lo) > .67
                label = format(v, fmt) if np.isfinite(v) else "—"
                if label.startswith("-") and float(label) == 0.:
                    label = label[1:]
                ax.text(j, i, label, ha="center", va="center",
                        color="white" if dark else INK, size=9.6)

    fig = frame("Text Compression (BPB)", "Bits per byte  ·  lower is better  ·  Mix = 45% EN + 30% Cosmo + 25% Code  ·  Wiki held out")
    data = [[r["weighted_bpb"], r.get("rare_bpb"), *(r["domains"][d]["bpb"] for d in ("en", "cosmo", "code", "wiki"))]
            for r in rows]
    heat(fig.add_axes([.075, .17, .53, .49]), data, ["Mix", "Rare", "EN", "Cosmo", "Code", "Wiki"],
         "BPB by Domain", ".4f")
    ax = fig.add_axes([.69, .17, .257, .49])
    ax.axvline(0., color=GRID, lw=1.6, zorder=0)
    for i, name in enumerate(names):
        if i:
            comp = ci["comparisons"][name+"_minus_"+ids[0]]["weighted"]["bpb"]
            lo, hi = comp["ci95"]
            ax.plot([lo, hi], [i, i], lw=2, color=colors[i])
            ax.scatter(comp["delta"], i, color=colors[i], s=40)
        else:
            ax.scatter(0., i, color=colors[i], s=40)
    ax.set_yticks(y, ids)
    ax.set_ylim(len(names)-.5, -.5)
    ax.set_title(f"Δ Mix vs {ids[0]}  ·  95% CI", loc="left", pad=36)
    ax.tick_params(length=0)
    ax.set_xlabel(f"Paired bootstrap, {ci['draws']} draws")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.locator_params(axis="x", nbins=4)
    save(fig, 0)

    fig = frame("State Tracking (StateBench-Mini)", "Post-probe accuracy, %  ·  final 1,024 tokens in each pair are identical")
    tasks = ("parity", "multi_flag", "S3", "S5", "python_swap", "pointer")
    metrics = [r.get("state_probe", {}).get("after", {}) if r.get("state_probe") else {} for r in rows]
    if any(metrics):
        def pct(r, key, metric="accuracy"):
            return 100*r.get(key, {}).get(metric, float("nan"))
        heat(fig.add_axes([.075, .16, .55, .50]), [[pct(r, k) for k in tasks] for r in metrics],
             ["Parity", "Flags", "S₃", "S₅", "Python", "Pointer"], "StateBench-Mini Tasks", ".1f", limits=(0, 100))
        metrics2 = ("flip_rate", "donor_accuracy", "both_correct_and_switched")
        heat(fig.add_axes([.695, .16, .25, .50]), [[pct(r, "pointer", k) for k in metrics2] for r in metrics],
             ["Flip", "Donor", "Both"], "Causal State Swap (S)", ".1f", limits=(0, 100))
        n = next(r["pointer"]["n"] for r in metrics if r)
        fig.text(.055, .087, f"{n} examples/task.    Flip = output changed.    Donor = matches donor target after S swap.    Both = both sides correct.",
                 color=MUTED, size=9.4)
    else:
        fig.text(.5, .49, "StateBench-Mini disabled for this run", ha="center", size=14)
    save(fig, 1)

    fig = frame("Online Bayesian ConfidenceGuard", "Gain vs B0 in milli-BPB  ·  positive means improvement")
    domains = ("en", "cosmo", "code", "wiki", "overwrite")
    labels = ["EN", "Cosmo", "Code", "Wiki", "Edits"]
    extent = max(.01, max(1000*abs(d["bpb"]["B0"] - d["bpb"][key]) for r in rows
                           for d in r["bayes"]["domains"].values() for key in ("B1", "B2", "B3")))
    for j, (key, title) in enumerate((("B1", "B1   Calibrated Multiplier"),
                                      ("B2", "B2   Two Experts"), ("B3", "B3   Safe Online Mixture"))):
        values = []
        for r in rows:
            stats = r["bayes"]["domains"]
            values.append([1000*(stats[k]["bpb"]["B0"] - stats[k]["bpb"][key]) for k in domains])
        heat(fig.add_axes([.062+.318*j, .165, .265, .49]), values, labels, title, ".2f", symmetric=True,
             limits=(-extent, extent))
    save(fig, 2)

    fig = (frame("Compute & Memory", "Full-size model matrices  ·  context 1,024  ·  main KV excl. CopyDoc & MTP")
           if synthetic else frame("Throughput & Memory", "Steady-state training throughput  ·  BF16 weights & main KV excl. CopyDoc & MTP"))
    columns = (("Train, k tok/s", [r["train"]["tok_s"]/1000 for r in rows]),
               ("Peak VRAM, GiB", [r["train"]["peak_vram_bytes"]/2**30 for r in rows]),
               ("Weights, MiB", [r["cost"]["bf16_weights_bytes"]/2**20 for r in rows]),
               ("Main KV, MiB", [r["cost"]["kv_bf16_bytes"]/2**20 for r in rows]))
    if synthetic:
        columns = (("MFLOP / token", [r["cost"]["flops_token"]/1e6 for r in rows]),
                   ("With MTP, MFLOP", [r["cost"]["train_forward_flops_token"]/1e6 for r in rows]), *columns[2:])
    for j, (title, values) in enumerate(columns):
        ax = fig.add_axes([.075+j*.226, .155, .182, .54])
        ax.barh(y, values, color=colors, height=.54)
        ax.set_xlim(0, max(1., max(values)*1.5))
        ax.set_ylim(len(names)-.5, -.5)
        ax.set_yticks(y, ids)
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", pad=14)
        for i, value in enumerate(values):
            ax.text(value, i, f"  {value:.2f}", va="center", size=9.2)
    save(fig, 3)

