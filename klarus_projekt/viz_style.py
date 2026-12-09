# -*- coding: utf-8 -*-
"""
Shared visual identity for the VMM Student Performance EDA.

Palette values come from the dataviz reference palette (light mode):
categorical slots 1-8, status good/critical, blue sequential ramp and the
blue<->red diverging pair with a neutral grey midpoint.  The palette is used
unchanged, so the documented CVD / contrast validation applies.

Colour jobs used in this project
--------------------------------
categorical (identity) : CAT slots, fixed order, never cycled
ordinal (ordered)      : ORD_BLUE, one hue, monotone lightness
sequential (magnitude) : SEQ_BLUE
diverging (polarity)   : DIVERGING
status (pass/fail)     : PASS / FAIL, always paired with a text label
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# ── surfaces & ink ───────────────────────────────────────────────────────────
SURFACE  = "#fcfcfb"
INK      = "#0b0b0b"
INK2     = "#52514e"
MUTED    = "#898781"
GRID     = "#e1e0d9"
BASELINE = "#c3c2b7"
WHITE    = "#ffffff"

# ── categorical slots (fixed order, validated adjacent pairs) ────────────────
CAT = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#6250d6",  # 7 violet
    "#e34948",  # 8 red
]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = CAT

# ── status (reserved meaning, never used as "series 4") ──────────────────────
PASS    = "#0ca30c"
FAIL    = "#d03b3b"
WARNING = "#fab219"
SERIOUS = "#ec835a"

# ── sequential / ordinal blue ramp ───────────────────────────────────────────
SEQ_BLUE = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
    "#0d366b",
]

# ordinal ramps: light end stays >= 2:1 on the light surface
ORD_BLUE_3 = ["#86b6ef", "#2a78d6", "#0d366b"]
ORD_BLUE_4 = ["#86b6ef", "#3987e5", "#256abf", "#0d366b"]
ORD_BLUE_5 = ["#86b6ef", "#5598e7", "#2a78d6", "#184f95", "#0d366b"]

# ── diverging pair: blue <-> grey <-> red ────────────────────────────────────
DIVERGING = mcolors.LinearSegmentedColormap.from_list(
    "vmm_blue_red",
    ["#0d366b", "#184f95", "#2a78d6", "#86b6ef", "#cde2fb",
     "#f0efec",
     "#f6c9c9", "#e88b8b", "#d03b3b", "#a12323", "#6f1010"],
)
SEQ_CMAP = mcolors.LinearSegmentedColormap.from_list("vmm_blue", SEQ_BLUE)

# ── global rcParams ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": BASELINE,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK2,
    "axes.labelsize": 10.5,
    "axes.labelweight": "normal",
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlepad": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.alpha": 0.9,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.frameon": False,
    "legend.fontsize": 9.5,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
})


# ── helpers ──────────────────────────────────────────────────────────────────
def save_fig(fig, path):
    """Save with a consistent surface and tight bounding box."""
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  saved: {path}")


def fig_headline(fig, headline, subtitle=None, x=0.012, y=0.985, top=0.86):
    """Figure-level headline + subtitle for multi-panel figures."""
    fig.text(x, y, headline, fontsize=14, fontweight="bold",
             color=INK, ha="left", va="top")
    if subtitle:
        fig.text(x, y - 0.052, subtitle, fontsize=9.8,
                 color=INK2, ha="left", va="top")
    fig.subplots_adjust(top=top)


def ax_headline(ax, headline, subtitle=None, pad=24):
    """Axes-level headline + subtitle for single-panel figures."""
    ax.set_title(headline, loc="left", pad=pad)
    if subtitle:
        ax.text(0.0, 1.022, subtitle, transform=ax.transAxes,
                fontsize=9.5, color=INK2, ha="left", va="bottom")


def annotate_bars(ax, bars, values, fmt="{:.0f}", offset=2,
                  color=INK2, fontsize=9, weight="bold"):
    """Direct label above each vertical bar."""
    for bar, value in zip(bars, values):
        ax.annotate(fmt.format(value),
                    xy=(bar.get_x() + bar.get_width() / 2,
                        bar.get_height()),
                    xytext=(0, offset), textcoords="offset points",
                    ha="center", va="bottom", fontsize=fontsize,
                    color=color, fontweight=weight)


def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a proportion (returns low, high in 0-1)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def p_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def kruskal_epsilon_sq(groups):
    """Effect size epsilon-squared for a Kruskal-Wallis test."""
    from scipy import stats
    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    k = len(groups)
    eps = max(0.0, (h - k + 1) / (n - k)) if n > k else 0.0
    return h, p, eps


def recolor_heatmap_text(ax, dark_threshold=0.45):
    """Flip annotation text to white on dark cells (value parsed from label)."""
    for text in ax.texts:
        try:
            value = float(text.get_text())
        except ValueError:
            continue
        text.set_color(WHITE if abs(value) >= dark_threshold else INK)
