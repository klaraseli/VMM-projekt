# -*- coding: utf-8 -*-
"""
Shared style, data loading and statistics helpers for the VMM project.

Every figure in this project is produced by these scripts from
`student_cleaned.csv`.  No image is hand-drawn or AI-generated: each PNG is
matplotlib output whose numbers come from the data at run time.

Palette
-------
A vivid light-mode categorical palette (Tailwind-600 family).  It was checked
computationally in OKLab with protanopia/deuteranopia simulation (Machado et
al. 2009, severity 1.0) before use:

  * adjacent CVD separation (worst pair) = 9.3 dE  (target >= 8)
  * adjacent normal-vision separation   = 19.2 dE (floor >= 15)
  * first three slots under all-pairs   = 11.5 dE CVD / 28.4 normal
  * OKLCH lightness range 0.54-0.70, minimum chroma 0.11

Three fills (orange, green, amber) sit just below 3:1 against white, so every
figure that uses them also carries direct labels or a table-like annotation
(the "relief rule").  Pass/fail uses the reserved status colours, not a
categorical slot.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "student_cleaned.csv"
OUT_DIR = ROOT / "plots"
OUT_DIR.mkdir(exist_ok=True)
PASS_MARK = 10          # assumption: conventional Portuguese 0-20 pass mark
RANDOM_STATE = 42
N_BOOT = 200

# ── surfaces & ink ───────────────────────────────────────────────────────────
SURFACE = "#FFFFFF"
INK = "#0B0B0F"
INK2 = "#3F3F46"
MUTED = "#71717A"
GRID = "#E4E4E7"
BASELINE = "#A1A1AA"
WHITE = "#FFFFFF"

# ── vivid categorical slots (fixed order, never cycled) ─────────────────────
CAT = [
    "#2563EB",  # 1 blue
    "#F97316",  # 2 orange
    "#10B981",  # 3 green
    "#DB2777",  # 4 pink
    "#7C3AED",  # 5 violet
    "#0891B2",  # 6 cyan
    "#DC2626",  # 7 red
    "#CA8A04",  # 8 amber
]
BLUE, ORANGE, GREEN, PINK, VIOLET, CYAN, RED, AMBER = CAT

# ── reserved status colours (pass / fail, never "series 4") ─────────────────
PASS = "#0CA30C"
FAIL = "#D03B3B"
WARNING = "#FAB219"
SERIOUS = "#EC835A"

# ── sequential blue ramp (magnitude) ────────────────────────────────────────
SEQ_BLUE = [
    "#DBEAFE", "#BFDBFE", "#93C5FD", "#60A5FA", "#3B82F6",
    "#2563EB", "#1D4ED8", "#1E40AF", "#1E3A8A", "#172554",
]
SEQ_CMAP = mcolors.LinearSegmentedColormap.from_list("vmm_blue", SEQ_BLUE)

# ordinal ramps: one hue, monotone lightness, light end >= 2:1 on white
ORD_BLUE_3 = ["#60A5FA", "#2563EB", "#1E3A8A"]
ORD_BLUE_4 = ["#60A5FA", "#3B82F6", "#2563EB", "#1E3A8A"]
ORD_BLUE_5 = ["#60A5FA", "#3B82F6", "#2563EB", "#1D4ED8", "#172554"]

# ── diverging pair: blue <-> neutral <-> red (polarity) ─────────────────────
DIVERGING = mcolors.LinearSegmentedColormap.from_list(
    "vmm_blue_red",
    ["#0B2E6F", "#1D4ED8", "#60A5FA", "#DBEAFE",
     "#FFFFFF",
     "#FEE2E2", "#FCA5A5", "#EF4444", "#B91C1C", "#7F1D1D"],
)

# ── global rcParams ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.edgecolor": BASELINE,
    "axes.linewidth": 1.0,
    "axes.labelcolor": INK2,
    "axes.labelsize": 10.5,
    "axes.titlecolor": INK,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.titlepad": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.9,
    "grid.alpha": 1.0,
    "axes.axisbelow": True,
    "xtick.color": BASELINE,
    "ytick.color": BASELINE,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.frameon": False,
    "legend.fontsize": 9.5,
    "lines.linewidth": 2.4,
    "lines.markersize": 7,
})


# ── loading ─────────────────────────────────────────────────────────────────
BINARY_FEATURES = {
    "school": ("GP", "MS"),
    "sex": ("Female", "Male"),
    "address": ("Rural", "Urban"),
    "famsize": ("≤3", ">3"),
    "Pstatus": ("Apart", "Together"),
    "schoolsup": ("No", "Yes"),
    "famsup": ("No", "Yes"),
    "paid": ("No", "Yes"),
    "activities": ("No", "Yes"),
    "nursery": ("No", "Yes"),
    "higher": ("No", "Yes"),
    "internet": ("No", "Yes"),
    "romantic": ("No", "Yes"),
}

ORDINAL_FEATURES = {
    "Medu": ("Mother's education", ["None", "Primary", "5–9th", "Secondary", "Higher"]),
    "Fedu": ("Father's education", ["None", "Primary", "5–9th", "Secondary", "Higher"]),
    "traveltime": ("Travel time", ["<15 m", "15–30 m", "30–60 m", ">1 h"]),
    "studytime": ("Weekly study time", ["<2 h", "2–5 h", "5–10 h", ">10 h"]),
    "failures": ("Past class failures", ["0", "1", "2", "3"]),
    "famrel": ("Family relations", ["Very bad", "Bad", "Neutral", "Good", "Excellent"]),
    "freetime": ("Free time", ["Very low", "Low", "Medium", "High", "Very high"]),
    "goout": ("Going out", ["Very low", "Low", "Medium", "High", "Very high"]),
    "Dalc": ("Workday alcohol", ["Very low", "Low", "Medium", "High", "Very high"]),
    "Walc": ("Weekend alcohol", ["Very low", "Low", "Medium", "High", "Very high"]),
    "health": ("Health status", ["Very bad", "Bad", "Neutral", "Good", "Very good"]),
}

NOMINAL = ["Mjob", "Fjob", "reason", "guardian"]
DESC = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid",
    "activities", "nursery", "higher", "internet", "romantic", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
DISPLAY = {
    "school": "School (GP/MS)", "sex": "Sex (F/M)", "age": "Age",
    "address": "Address (R/U)", "famsize": "Family size",
    "Pstatus": "Parents together", "Medu": "Mother's education",
    "Fedu": "Father's education", "traveltime": "Travel time",
    "studytime": "Study time", "failures": "Past failures",
    "schoolsup": "School support", "famsup": "Family support",
    "paid": "Paid classes", "activities": "Activities", "nursery": "Nursery",
    "higher": "Higher-ed aspiration", "internet": "Internet",
    "romantic": "Romantic relationship", "famrel": "Family relations",
    "freetime": "Free time", "goout": "Going out", "Dalc": "Workday alcohol",
    "Walc": "Weekend alcohol", "health": "Health", "absences": "Absences",
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    df["Pass"] = (df["G3"] >= PASS_MARK).astype(int)
    return df


def nominal_from_dummies(df: pd.DataFrame, prefix: str) -> pd.Series:
    cols = [c for c in df.columns if c.startswith(prefix + "_")]
    return (df[cols].idxmax(axis=1)
            .str.replace(prefix + "_", "", regex=False))


# ── figure helpers ─────────────────────────────────────────────────────────
def save_fig(fig, filename: str) -> None:
    path = OUT_DIR / filename
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  saved: {path.relative_to(ROOT)}")


def fig_headline(fig, headline, subtitle=None, x=0.012, y=0.985, top=0.86):
    fig.text(x, y, headline, fontsize=15, fontweight="bold",
             color=INK, ha="left", va="top")
    if subtitle:
        wrapped = textwrap.fill(subtitle, width=int(fig.get_figwidth() * 13.2))
        fig.text(x, y - 0.043, wrapped, fontsize=10,
                 color=INK2, ha="left", va="top")
    fig.subplots_adjust(top=top)


def ax_headline(ax, headline, subtitle=None, pad=30):
    if subtitle:
        wrapped = textwrap.fill(subtitle, width=int(ax.figure.get_figwidth() * 12.4))
        n_lines = wrapped.count("\n") + 1
        ax.set_title(headline, loc="left", pad=max(pad, 20 + 15 * n_lines))
        ax.annotate(wrapped, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 7), textcoords="offset points",
                    fontsize=9.8, color=INK2, ha="left", va="bottom")
    else:
        ax.set_title(headline, loc="left", pad=pad)


def annotate_bars(ax, bars, values, fmt="{:.0f}", offset=2,
                  color=INK2, fontsize=8.8, weight="bold"):
    for bar, value in zip(bars, values):
        ax.annotate(fmt.format(value),
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, offset), textcoords="offset points",
                    ha="center", va="bottom", fontsize=fontsize,
                    color=color, fontweight=weight)


def recolor_heatmap_text(ax, dark_threshold=0.45):
    for text in ax.texts:
        try:
            value = float(text.get_text())
        except ValueError:
            continue
        text.set_color(WHITE if abs(value) >= dark_threshold else INK)


# ── statistics helpers ─────────────────────────────────────────────────────
def wilson_ci(k, n, z=1.96):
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
    from scipy import stats
    groups = [np.asarray(g) for g in groups if len(g) > 0]
    if len(groups) < 2:
        return np.nan, np.nan, np.nan
    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    k = len(groups)
    eps = max(0.0, (h - k + 1) / (n - k)) if n > k else 0.0
    return h, p, eps


def write_json(filename: str, payload: dict) -> None:
    path = OUT_DIR / filename
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    print(f"  saved: {path.relative_to(ROOT)}")
