#!/usr/bin/env python3
"""The paper's per-model figure for the primary outcome (fyp-paper#5: "a chart of the two arms per model on the
primary outcome"), from confirmatory_analysis.py's --json output.

One row per main model, in the order the analysis lists them:
  left panel   each arm's mean usable target-function mutation over the paired instances
               (instruct: circle, kg_only: square, joined by a thin line)
  right panel  the paired difference kg_only - instruct with its 95% bootstrap interval, a zero line,
               the dot filled when the difference is significant after Holm's adjustment, and kg_only's
               input-token saving written beside it
Breadth models are left out: their estimates are weighted by repository and reported apart (#7 section 7).

Usage:
  python3 scripts/plot_primary.py --results results.json --out primary.pdf [--population confirmatory]
Needs matplotlib.
"""

import argparse
import json
import sys

INSTRUCT = "#257de0"   # categorical slot 1 (blue), validated with slot 2 for colour-vision deficiency
KG_ONLY = "#f47230"    # categorical slot 2 (orange); shape and labels carry identity too
INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"


def rows_from(results, population="confirmatory"):
    """[(model, instruct mean, kg_only mean, d, [lo, hi] or None, holm significant or None, saving % or None, n)]"""
    out = []
    for m in results.get("models", []):
        if m.get("role", "main") != "main":
            continue
        pop = (m.get("populations") or {}).get(population) or {}
        p = pop.get("primary") or {}
        arms = p.get("mean_by_arm") or {}
        holm = ((pop.get("holm") or {}).get("primary") or {}).get("significant")
        saving = (m.get("prompt_length") or {}).get("input_token_saving_percent")
        out.append((m["model"], arms.get("instruct"), arms.get("kg_only"), p.get("mean_d"),
                    p.get("ci95_mean_d"), holm, saving, p.get("instances")))
    return out


def plot(rows, out, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(rows)
    if not n:
        raise SystemExit("no main model in the results")
    plt.rcParams.update({"font.size": 7.5, "font.family": "sans-serif", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 0.42 * n + 1.0), sharey=True,
                                   gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.08})
    ys = list(range(n))[::-1]

    levels = [v for r in rows for v in (r[1], r[2]) if v is not None]
    hi_level = max(levels) if levels else 1.0
    for y, (model, a, b, d, ci, sig, saving, k) in zip(ys, rows):
        if a is not None and b is not None:
            ax1.plot([a, b], [y, y], color=MUTED, lw=1, zorder=1)
        if a is not None:
            ax1.scatter([a], [y], s=34, marker="o", color=INSTRUCT, edgecolor="white", linewidth=1.5, zorder=3)
        if b is not None:
            ax1.scatter([b], [y], s=30, marker="s", color=KG_ONLY, edgecolor="white", linewidth=1.5, zorder=3)
        if d is None:
            ax2.text(0, y, "no estimate", ha="center", va="center", color=MUTED)
            continue
        if ci:
            ax2.plot(ci, [y, y], color=INK, lw=1.5, solid_capstyle="round", zorder=2)
        ax2.scatter([d], [y], s=30, marker="o", zorder=3, linewidth=1.5,
                    color=INK if sig else "white", edgecolor=INK)
        label = f"{d:+.1f}".replace("-", "\u2212") + (f"   {saving:.0f}% fewer input tokens" if saving is not None and saving >= 0
                               else f"   {-saving:.0f}% more input tokens" if saving is not None else "")
        ax2.annotate(label, (1.0, y), xycoords=("axes fraction", "data"), xytext=(6, 0),
                     textcoords="offset points", va="center", ha="left", color=INK, fontsize=7)

    ax1.set_yticks(ys)
    ax1.set_yticklabels([f"{r[0]}  (n={r[7]})" if r[7] is not None else r[0] for r in rows])
    ax1.set_xlim(0, hi_level * 1.12 + 1)
    ax1.set_xlabel("Usable target-function mutation (mean, points)")
    ax2.axvline(0, color=MUTED, lw=1, zorder=0)
    spans = [abs(x) for r in rows if r[4] for x in r[4]] + [abs(r[3]) for r in rows if r[3] is not None]
    lim = (max(spans) if spans else 1.0) * 1.15 + 0.5
    ax2.set_xlim(-lim, lim)
    ax2.set_xlabel("kg_only − instruct (points, 95% CI)")
    for ax in (ax1, ax2):
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, n - 0.4)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=INSTRUCT, markeredgecolor="white", label="instruct"),
               Line2D([], [], marker="s", ls="", color=KG_ONLY, markeredgecolor="white", label="kg_only"),
               Line2D([], [], marker="o", ls="", color=INK, label="significant (Holm)"),
               Line2D([], [], marker="o", ls="", color="white", markeredgecolor=INK, label="not significant")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1.2)
    if title:
        fig.suptitle(title, y=1.08, fontsize=8)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="confirmatory_analysis.py --json output")
    ap.add_argument("--out", required=True, help="figure file (.pdf for the paper, .png to look at)")
    ap.add_argument("--population", default="confirmatory",
                    choices=("confirmatory", "all_including_development"))
    ap.add_argument("--title")
    args = ap.parse_args(argv)
    with open(args.results) as f:
        rows = rows_from(json.load(f), args.population)
    plot(rows, args.out, args.title)
    for r in rows:
        print(f"{r[0]}: instruct {r[1]}, kg_only {r[2]}, d {r[3]}, CI {r[4]}, Holm {r[5]}, saving {r[6]}, n {r[7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
