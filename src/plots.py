"""Shared chart formatting for the report and notebooks."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

NAVY = "#17365A"
BLUE = "#216298"
TEAL = "#007466"
RED = "#B74527"
SLATE = "#506477"
GRID = "#DCE4EB"
PALETTE = [NAVY, "#4672A4", "#806591", "#A17538", TEAL, "#B74527"]


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": GRID, "axes.labelcolor": SLATE, "axes.titlecolor": NAVY,
        "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 14,
        "text.color": NAVY, "xtick.color": SLATE, "ytick.color": SLATE,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 14,
        "legend.frameon": False, "axes.axisbelow": True,
    })


def finish(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight", pad_inches=0.18)
    plt.show()
    plt.close(fig)


def district_map(wide):
    ordered = wide.loc[wide.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(11.3, 12.3), layout="constrained")
    colors = LinearSegmentedColormap.from_list("service", ["#A43820", "#F2A264", "#F9F6EF", "#81BCB6", "#00665C"])
    image = ax.imshow(ordered, aspect="auto", cmap=colors,
                      norm=TwoSlopeNorm(vmin=80, vcenter=96.5, vmax=100))
    ax.set_xticks(range(len(wide.columns)), [t.replace("FY20", "FY") for t in wide.columns],
                  rotation=45, ha="left", fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ordered)), ordered.index, fontsize=9)
    ax.set_title("District on-time rates by fiscal quarter", pad=20)
    for x in [3.5, 7.5, 11.5]:
        ax.axvline(x, color="white", lw=2.2)
    cbar = fig.colorbar(image, ax=ax, pad=0.025, shrink=0.56, ticks=[80, 86, 92, 96.5, 98, 100])
    cbar.set_label("On-time rate (%)", labelpad=10)
    cbar.outline.set_visible(False)
    return fig


def capacity_chart(curves):
    fig, ax = plt.subplots(figsize=(9.5, 5.2), layout="constrained")
    ax.plot([0, 50], [0, 1], linestyle=":", color=SLATE, label="Random selection")
    palette = {"Previous-quarter rate": NAVY, "Random forest": TEAL, "PatchTST": RED}
    for model, group in curves.groupby("model", sort=False):
        ax.plot([0] + group.k.tolist(), [0] + group.recall.tolist(), label=model,
                color=palette[model], linewidth=2.4)
        at_ten = group[group.k == 10]
        ax.scatter(at_ten.k, at_ten.recall, color=palette[model], s=45, zorder=5)
    ax.axvline(10, lw=1, ls="--", color=SLATE)
    ax.set(xlim=(0, 50), ylim=(0, 1.04), xlabel="Districts reviewed per quarter",
           ylabel="Share of below-cutoff outcomes found")
    ax.set_xticks(np.arange(0, 51, 5))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color=GRID)
    ax.set_title("How much risk does a larger review list capture?")
    ax.legend(loc="lower right")
    return fig
