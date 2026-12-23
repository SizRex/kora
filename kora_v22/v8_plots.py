"""Light and GitHub dark figures. Evaluation and CPU fixtures have distinct labels."""
from __future__ import annotations

from pathlib import Path
import math

from v8_contract import NAMES


LABELS = ("Kora v2.1", "No head gate", "4-stream mHC", "Squared ReLU", "U-Net + values", "Kora v2.2 Ultra")
LIGHT = dict(bg="#ffffff", ink="#162333", dim="#526276", line="#d8e1e9", panel="#f3f6fa",
             accent="#1264b0", plus="#a9511c", minus="#087866", reference="#5e7086")
DARK = dict(bg="#0d1117", ink="#e6edf3", dim="#9dabbc", line="#303b49", panel="#151d27",
            accent="#79bcff", plus="#ffa778", minus="#56dbbc", reference="#a5b4c7")


def _number(value, spec=".4f"):
    return "n/a" if value is None or not math.isfinite(value) else format(value, spec)


def plot(out, results, ci, *, synthetic=False):
    """Render from measured dictionaries only. No fixed rankings or accuracy values."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    names = [name for name in NAMES if name in results]
    if not names or len(names) != len(results):
        raise ValueError("unknown or empty plot series")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    rows = [results[name] for name in names]
    ref = names[0][:2]
    ys = [.631 - .088*i for i in range(len(names))]
    context = ("SYNTHETIC CPU AUDIT   /   NO CORPUS SCORES" if synthetic
               else f"G4 BLACKWELL   /   {rows[0]['train']['tokens']/1e6:.1f}M TOKENS PER MODEL")
    for theme, suffix in ((LIGHT, ""), (DARK, "_dark")):
        def text(x, y, label, size=12, color="ink", bold=False, align="left", mono=False):
            fig.text(x, y, label, color=theme[color], ha=align, va="center", fontsize=size,
                     fontfamily="DejaVu Sans Mono" if mono else "DejaVu Sans",
                     fontweight="bold" if bold else "normal")

        def rule(x0, x1, y, color="line", lw=1.):
            fig.add_artist(Line2D((x0, x1), (y, y), transform=fig.transFigure,
                                  linewidth=lw, color=theme[color], solid_capstyle="round"))

        def rectangle(x, y, w, h, color):
            fig.add_artist(Rectangle((x, y), w, h, transform=fig.transFigure,
                                     facecolor=theme[color], edgecolor="none", zorder=-1))

        def frame(page, title, caption, footer):
            nonlocal fig
            fig = plt.figure(figsize=(14.4, 7.5), dpi=125, facecolor=theme["bg"])
            text(.042, .941, f"KORA  v2.2    /    ULTRA ARENA     {page:02d}   OF   05",
                 10, "accent", True)
            text(.958, .941, context, 10, "plus" if synthetic else "dim", True, "right")
            text(.041, .855, title, 25, bold=True)
            text(.042, .79, caption, 12, "dim")
            text(.05, .712, "CONTENDER", 10, "dim", True)
            rule(.042, .958, .68)
            for i, (name, y) in enumerate(zip(names, ys)):
                if i % 2 == 0:
                    rectangle(.042, y-.04, .916, .08, "panel")
                text(.05, y, name[:2], 12, "accent", True, mono=True)
                text(.082, y, LABELS[NAMES.index(name)], 12, bold=True)
            rule(.042, .958, .12)
            text(.042, .069, footer, 10.5, "dim")

        def save(key):
            path = out / f"v8_{key}{suffix}.png"
            tmp = path.with_suffix(".part.png")
            fig.savefig(tmp, facecolor=theme["bg"], metadata={"Software": "Kora v2.2 Ultra Arena"})
            plt.close(fig)
            tmp.replace(path)

        def column(x, label, values, spec=".4f", color="ink"):
            text(x, .712, label, 10, "dim", True, "right")
            for y, value in zip(ys, values):
                text(x, y, _number(value, spec), 12, color, False, "right", True)

        def interval(cx, y, delta, lo, hi, span):
            ink = "minus" if hi < 0 else "plus" if lo > 0 else "reference"
            rule(cx+lo*span, cx+hi*span, y, ink, 2.2)
            fig.add_artist(Line2D([cx+delta*span], [y], marker="o", markersize=7.,
                                  color=theme[ink], transform=fig.transFigure))

        fig = None
        frame(1, "Compression across held-out documents",
              f"Lower bits per byte are better. The interval shows the Mix change from {ref} over {ci['draws']:,} paired draws.",
              "Mix uses 45% English, 30% Cosmo and 25% code. Wiki is held out separately. Repeat-Rare uses the same mix weights.")
        column(.298, "MIX BPB", [r["weighted_bpb"] for r in rows], ".5f", "accent")
        column(.395, "WIKI", [r["domains"]["wiki"]["bpb"] for r in rows])
        column(.50, "REPEAT-RARE", [r["rare_bpb"] for r in rows])
        column(.595, "CODE", [r["domains"]["code"]["bpb"] for r in rows])
        items = [(0., 0., 0.)]
        for name in names[1:]:
            mix = ci["comparisons"][name+"_minus_"+ref]["weighted"]["bpb"]
            items.append((mix["delta"], *mix["ci95"]))
        cx = .745
        scale = .116 / max(.00001, max(abs(value) for item in items for value in item))
        text(cx, .712, "MIX CHANGE   /   95% CI", 10, "dim", True, "center")
        text(.946, .712, "DELTA", 10, "dim", True, "right")
        fig.add_artist(Line2D([cx, cx], [ys[-1]-.036, ys[0]+.036],
                              color=theme["line"], transform=fig.transFigure))
        for y, (delta, lo, hi) in zip(ys, items):
            interval(cx, y, delta, lo, hi, scale)
            text(.947, y, f"{delta:+.5f}", 11, "ink", False, "right", True)
        save("bpb")

        frame(2, "Training speed and memory budget",
              "Training includes the shared draft block. Inference uses only the main path unless speculation is enabled.",
              "Matrix FLOPs are per token at context 1,024. Full training includes backward and CE recomputation. KV includes CopyDoc and all drafts.")
        text(.254, .712, "TOKENS PER SECOND", 10, "dim", True)
        maximum = max(r["train"]["tok_s"] for r in rows)
        for y, row in zip(ys, rows):
            value = row["train"]["tok_s"]
            rectangle(.254, y-.009, .156, .018, "line")
            rectangle(.254, y-.009, .156*value/max(1., maximum), .018, "accent")
            text(.493, y, f"{value:,.0f}", 12, "ink", False, "right", True)
        column(.615, "MAIN MFLOPs", [r["cost"]["flops_token"]/1e6 for r in rows], ".3f")
        column(.738, "TRAIN MFLOPs", [r["cost"]["train_total_matrix_token"]/1e6 for r in rows], ".3f")
        column(.841, "KV MiB", [r["cost"]["kv_all_bf16_bytes"]/2**20 for r in rows], ".2f")
        column(.946, "DEAD SLOTS", [r["train"]["semantic_dead"]["union"] for r in rows], ".2%")
        save("efficiency")

        frame(3, "Bayesian guard on frozen predictions",
              "Cells compare the streaming guard with each model's original gate in millibits per byte.",
              "Negative values reduce coding cost. The final column is the worst document regret against that model. The theoretical limit is 1 bit.")
        for x, key, label in zip((.315, .439, .553, .661, .795),
                                 ("en", "cosmo", "code", "wiki", "overwrite"),
                                 ("ENGLISH", "COSMO", "CODE", "WIKI", "OVERWRITE")):
            text(x, .712, label, 10, "dim", True, "right")
            for y, row in zip(ys, rows):
                scores = row["bayes"]["domains"][key]["bpb"]
                change = 1000*(scores["B3"] - scores["B0"])
                text(x, y, f"{change:+.3f}", 12, "minus" if change < 0 else "plus",
                     False, "right", True)
        column(.946, "WORST BITS", [max(d["max_vs_Kora_bits"] for d in r["bayes"]["domains"].values())
                                    for r in rows], "+.4f")
        save("bayes_guard")

        frame(4, "How often does the verifier accept a draft?",
              "Teacher accuracy uses known tokens. Verification starts with the main model's greedy choice and uses its own proposals.",
              "All models use one draft. Tokens per call includes the guaranteed main token. Acceptance alone does not measure throughput.")
        d = [r["draft"] for r in rows]
        column(.326, "T+2 ACC.", [r["t_plus_2"]["accuracy"] for r in d], ".2%")
        text(.365, .712, "ACCEPTANCE RATE", 10, "dim", True)
        for y, row in zip(ys, d):
            rate = row["first_rate"]
            rectangle(.365, y-.009, .172, .018, "line")
            rectangle(.365, y-.009, .172*rate, .018, "accent")
            text(.62, y, f"{rate:.2%}", 12, "accent", False, "right", True)
        column(.805, "TOKENS / CALL", [r["mean_tokens_per_verification"] for r in d], ".4f")
        column(.946, "PREFIXES", [r["prefixes"] for r in d], ",d")
        save("draft")

        frame(5, "Reasoning and code likelihood",
              "The first four columns show accuracy. Lower bits per byte are better on the two code benchmarks.",
              "ARC-Easy, HellaSwag and PIQA use length-normalized scores. LAMBADA requires the full last word. No generated code is executed.")
        tasks = [r["benchmarks"] for r in rows]
        for x, key, label in ((.312, "arc", "ARC-EASY"), (.442, "hella", "HELLASWAG"),
                              (.548, "piqa", "PIQA"), (.675, "lambada", "LAMBADA")):
            metric = "exact" if key == "lambada" else "acc_norm"
            column(x, label, [t[key][metric] for t in tasks], ".2%")
        column(.826, "HUMANEVAL BPB", [t["human"]["bpb"] for t in tasks], ".4f", "accent")
        column(.946, "MBPP BPB", [t["mbpp"]["bpb"] for t in tasks], ".4f", "accent")
        save("benchmarks")
